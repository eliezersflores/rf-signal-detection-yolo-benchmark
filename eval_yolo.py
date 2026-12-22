'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Evaluates a fine-tuned detector on a chosen split of the CSRD2025 spectrogram
dataset.

Three groups of results are produced.

First, the standard Ultralytics detection metrics (mAP@0.5, mAP@0.5:0.95,
precision and recall), which place the results in the usual object-detection
frame of reference.

Second, an explicit box-level confusion count obtained by greedy matching of
predictions to ground-truth annotations at fixed confidence and IoU
thresholds. This reproduces, with a fully specified and reproducible matching
protocol, the probability of detection and the precision reported in the
conference paper. The conference version relied on the confusion matrix
plotted internally by the framework, whose operating point was never stated;
the matching implemented here makes that operating point explicit.

Third, a stratification of the probability of detection by the time-frequency
area of each annotated emission. The conference paper attributed its missed
detections to adverse conditions on qualitative grounds alone; the
stratification turns part of that claim into a measurement, by showing how
detection performance depends on how much of the time-frequency plane an
emission occupies.

A sweep over the confidence threshold is also stored, so that the F1-optimal
operating point of each model can be reported instead of an arbitrary one.

Usage:
    python eval_yolo.py --model yolo26m
    python eval_yolo.py --model yolo26m --split val --conf 0.25
'''

import argparse
import glob
import json
import os
import time

import numpy as np

import paths
from models import CONFIG_ORDER, MODELS, config_label, end2end_of, model_of

# EVALUATION OPERATING POINT
#
# CONF is the confidence threshold at which the box-level confusion counts are
# reported, and IOU_MATCH the IoU above which a prediction is accepted as a
# detection of a given annotation. The value 0.5 is the usual convention for
# detection and is what mAP@0.5 uses, so the reported probability of detection
# is directly comparable to it.

CONF = 0.25
IOU_MATCH = 0.5

# NMS IoU threshold used when generating predictions. Emissions in a
# spectrogram can be adjacent in frequency while sharing time support, so a
# permissive value is used to avoid suppressing neighbouring true emissions.
IOU_NMS = 0.6

# Confidence thresholds of the operating-point sweep.
CONF_SWEEP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

# Confidence floor used when generating predictions. Average precision needs
# the low-confidence tail of the ranked list, so this matches the value the
# Ultralytics validator uses internally; the sweep thresholds are applied on
# top of the resulting predictions.
AP_CONF_FLOOR = 0.001

# Area bins, in pixels, following the COCO convention for small, medium and
# large objects. Images are 640x640, so the bins are computed on absolute
# pixel areas.
AREA_BINS = (
    ('small', 0.0, 32.0 ** 2),
    ('medium', 32.0 ** 2, 96.0 ** 2),
    ('large', 96.0 ** 2, float('inf')),
)

LATENCY_WARMUP = 20
LATENCY_RUNS = 100


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--model', required=True, choices=CONFIG_ORDER)
    parser.add_argument('--split', default='test', choices=['val', 'test'])
    parser.add_argument('--conf', type=float, default=CONF)
    parser.add_argument('--iou-match', type=float, default=IOU_MATCH)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument(
        '--weights',
        default=None,
        help='Checkpoint to evaluate (defaults to the best.pt of the run).',
    )
    parser.add_argument(
        '--tag',
        default=None,
        help='Override the run name used for the weights path and the output '
             'directory (defaults to the model key). Needed when the same '
             'architecture is evaluated on more than one dataset variant, so '
             'that the results do not overwrite each other.',
    )
    parser.add_argument('--skip-existing', action='store_true')

    return parser.parse_args()


def read_ground_truth(split, img_size):
    '''Reads YOLO annotations as absolute xyxy boxes, keyed by image stem.'''
    gt = {}

    for label_path in sorted(glob.glob(os.path.join(paths.labels_dir(split), '*.txt'))):
        stem = os.path.splitext(os.path.basename(label_path))[0]
        boxes = []

        with open(label_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue

                xc, yc, w, h = (float(p) for p in parts[1:5])

                boxes.append([
                    (xc - w / 2.0) * img_size,
                    (yc - h / 2.0) * img_size,
                    (xc + w / 2.0) * img_size,
                    (yc + h / 2.0) * img_size,
                ])

        gt[stem] = np.array(boxes, dtype=np.float64).reshape(-1, 4)

    return gt


def iou_matrix(pred, gt):
    '''Pairwise IoU between two sets of xyxy boxes.'''
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), dtype=np.float64)

    px1, py1, px2, py2 = (pred[:, i][:, None] for i in range(4))
    gx1, gy1, gx2, gy2 = (gt[:, i][None, :] for i in range(4))

    ix1 = np.maximum(px1, gx1)
    iy1 = np.maximum(py1, gy1)
    ix2 = np.minimum(px2, gx2)
    iy2 = np.minimum(py2, gy2)

    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)

    area_p = np.clip(px2 - px1, 0, None) * np.clip(py2 - py1, 0, None)
    area_g = np.clip(gx2 - gx1, 0, None) * np.clip(gy2 - gy1, 0, None)

    union = area_p + area_g - inter

    return inter / np.maximum(union, 1e-12)


def match_image(pred_boxes, pred_conf, gt_boxes, conf_thr, iou_thr):
    '''Greedy confidence-ordered matching of predictions to annotations.

    Returns the number of true positives, false positives and the boolean mask
    of annotations that were detected. Each annotation can absorb at most one
    prediction, and each prediction can match at most one annotation, which is
    the standard protocol and the reason why duplicated detections of the same
    emission count as false positives.
    '''
    keep = pred_conf >= conf_thr
    pred_boxes = pred_boxes[keep]
    pred_conf = pred_conf[keep]

    order = np.argsort(-pred_conf)
    pred_boxes = pred_boxes[order]

    ious = iou_matrix(pred_boxes, gt_boxes)

    gt_taken = np.zeros(len(gt_boxes), dtype=bool)

    tp = 0
    fp = 0

    for p in range(len(pred_boxes)):
        if len(gt_boxes) == 0:
            fp += 1
            continue

        candidates = ious[p].copy()
        candidates[gt_taken] = -1.0

        best = int(np.argmax(candidates))

        if candidates[best] >= iou_thr:
            gt_taken[best] = True
            tp += 1
        else:
            fp += 1

    return tp, fp, gt_taken


def confusion_counts(predictions, gt, conf_thr, iou_thr, per_image=False):
    '''Aggregates the box-level confusion counts over a whole split.

    When per_image is set, the per-image (TP, FP, FN) triples are returned as
    well. They are what makes an uncertainty estimate possible: resampling
    images with replacement and recomputing the aggregate gives a bootstrap
    confidence interval, without re-running inference. Without such an
    interval, two models differing by a few tenths of a point cannot honestly
    be ranked.
    '''
    tp = 0
    fp = 0
    fn = 0

    detected_area = []
    missed_area = []
    triples = []

    for stem, gt_boxes in gt.items():
        pred_boxes, pred_conf = predictions.get(
            stem, (np.zeros((0, 4)), np.zeros(0))
        )

        i_tp, i_fp, gt_taken = match_image(
            pred_boxes, pred_conf, gt_boxes, conf_thr, iou_thr,
        )

        i_fn = int((~gt_taken).sum())

        tp += i_tp
        fp += i_fp
        fn += i_fn

        if per_image:
            triples.append((i_tp, i_fp, i_fn))

        if len(gt_boxes):
            areas = (
                (gt_boxes[:, 2] - gt_boxes[:, 0])
                * (gt_boxes[:, 3] - gt_boxes[:, 1])
            )
            detected_area.extend(areas[gt_taken].tolist())
            missed_area.extend(areas[~gt_taken].tolist())

    n_gt = tp + fn
    n_pred = tp + fp

    record = {
        'conf': conf_thr,
        'iou_match': iou_thr,
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'n_annotations': int(n_gt),
        'n_predictions': int(n_pred),
        'pd': float(tp / n_gt) if n_gt else 0.0,
        'precision': float(tp / n_pred) if n_pred else 0.0,
        'f1': float(2 * tp / max(2 * tp + fp + fn, 1)),
    }

    if per_image:
        record['per_image'] = triples

    return record, np.array(detected_area), np.array(missed_area)


def average_precision(scores, is_tp, n_gt):
    '''Area under the precision-recall curve for a single class.

    Detections from all images are pooled and ranked by confidence, which is
    how average precision is defined; the interpolated form used here is the
    all-points variant adopted by the COCO evaluation.
    '''
    if n_gt == 0:
        return 0.0

    if len(scores) == 0:
        return 0.0

    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(is_tp, dtype=np.float64)[order]

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1.0 - tp)

    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Make precision monotonically decreasing, then integrate over recall.
    precision = np.maximum.accumulate(precision[::-1])[::-1]

    recall = np.concatenate(([0.0], recall))
    precision = np.concatenate(([precision[0]], precision))

    return float(np.sum(np.diff(recall) * precision[1:]))


def ap_detections(predictions, gt, iou_thr):
    '''Per-image (scores, tp flags, number of annotations) for AP bootstrap.

    Stored per image rather than pooled, so that a resample over images can
    recompute average precision from scratch. Pooling first would make the
    resampling unit a detection, which would understate the uncertainty
    because detections within an image are not independent.
    '''
    per_image = []

    for stem, gt_boxes in gt.items():
        pred_boxes, pred_conf = predictions.get(
            stem, (np.zeros((0, 4)), np.zeros(0))
        )

        order = np.argsort(-pred_conf)
        pred_boxes = pred_boxes[order]
        pred_conf = pred_conf[order]

        ious = iou_matrix(pred_boxes, gt_boxes)
        gt_taken = np.zeros(len(gt_boxes), dtype=bool)

        flags = np.zeros(len(pred_boxes), dtype=np.int8)

        for p in range(len(pred_boxes)):
            if len(gt_boxes) == 0:
                continue

            candidates = ious[p].copy()
            candidates[gt_taken] = -1.0
            best = int(np.argmax(candidates))

            if candidates[best] >= iou_thr:
                gt_taken[best] = True
                flags[p] = 1

        per_image.append({
            'scores': pred_conf.tolist(),
            'tp': flags.tolist(),
            'n_gt': int(len(gt_boxes)),
        })

    return per_image


def bootstrap_ap_ci(per_image, n_resamples=1000, alpha=0.05, seed=0):
    '''Percentile bootstrap confidence interval for average precision.'''
    if not per_image:
        return {}

    rng = np.random.default_rng(seed)
    n = len(per_image)

    scores = [np.asarray(d['scores']) for d in per_image]
    flags = [np.asarray(d['tp']) for d in per_image]
    n_gts = np.array([d['n_gt'] for d in per_image])

    point = average_precision(
        np.concatenate(scores) if n else np.zeros(0),
        np.concatenate(flags) if n else np.zeros(0),
        int(n_gts.sum()),
    )

    samples = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples.append(average_precision(
            np.concatenate([scores[i] for i in idx]),
            np.concatenate([flags[i] for i in idx]),
            int(n_gts[idx].sum()),
        ))

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)

    return {
        'ap50': point,
        'ap50_ci': [float(np.percentile(samples, lo)),
                    float(np.percentile(samples, hi))],
        'n_resamples': n_resamples,
    }


def bootstrap_ci(triples, n_resamples=2000, alpha=0.05, seed=0):
    '''Percentile bootstrap confidence intervals over images.

    Images are the independent sampling unit here, not boxes: boxes within one
    spectrogram share a scene and a noise realization, so resampling boxes
    would understate the uncertainty.
    '''
    rng = np.random.default_rng(seed)
    counts = np.asarray(triples, dtype=np.float64)

    if len(counts) == 0:
        return {}

    idx = rng.integers(0, len(counts), size=(n_resamples, len(counts)))
    sums = counts[idx].sum(axis=1)

    tp, fp, fn = sums[:, 0], sums[:, 1], sums[:, 2]

    pd_ = tp / np.maximum(tp + fn, 1)
    prec = tp / np.maximum(tp + fp, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)

    return {
        'n_resamples': n_resamples,
        'alpha': alpha,
        'pd_ci': [float(np.percentile(pd_, lo)), float(np.percentile(pd_, hi))],
        'precision_ci': [float(np.percentile(prec, lo)), float(np.percentile(prec, hi))],
        'f1_ci': [float(np.percentile(f1, lo)), float(np.percentile(f1, hi))],
    }


def area_stratified_pd(detected_area, missed_area):
    '''Probability of detection within each time-frequency area bin.'''
    rows = []

    for name, lo, hi in AREA_BINS:
        n_det = int(((detected_area >= lo) & (detected_area < hi)).sum())
        n_mis = int(((missed_area >= lo) & (missed_area < hi)).sum())
        total = n_det + n_mis

        rows.append({
            'bin': name,
            'area_min_px': lo,
            'area_max_px': None if hi == float('inf') else hi,
            'n_annotations': total,
            'detected': n_det,
            'missed': n_mis,
            'pd': float(n_det / total) if total else None,
        })

    return rows


def collect_predictions(model, split, imgsz, conf_floor, iou_nms, end2end=None):
    '''Runs inference over a split and returns boxes and scores per image.

    Predictions are generated once, at a permissive confidence floor, and the
    confidence thresholds of the sweep are applied afterwards during matching.
    This keeps the sweep cheap and guarantees that every operating point is
    computed from exactly the same set of raw detections. end2end selects
    the inference mode of YOLOv26 (see models.py); None keeps the default.
    '''
    image_paths = sorted(
        p for p in glob.glob(os.path.join(paths.images_dir(split), '*'))
        if os.path.splitext(p)[1].lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif'}
    )

    predictions = {}

    for i in range(0, len(image_paths), 32):
        chunk = image_paths[i:i + 32]

        results = model.predict(
            source=chunk,
            imgsz=imgsz,
            conf=conf_floor,
            iou=iou_nms,
            save=False,
            verbose=False,
            end2end=end2end,
        )

        for path, res in zip(chunk, results):
            stem = os.path.splitext(os.path.basename(path))[0]

            if res.boxes is None or len(res.boxes) == 0:
                predictions[stem] = (np.zeros((0, 4)), np.zeros(0))
                continue

            predictions[stem] = (
                res.boxes.xyxy.cpu().numpy().astype(np.float64),
                res.boxes.conf.cpu().numpy().astype(np.float64),
            )

        if (i + len(chunk)) % 320 == 0:
            print(f'  inference: {i + len(chunk)}/{len(image_paths)} images',
                  flush=True)

    return predictions, image_paths


def measure_latency(model, image_path, imgsz, conf, iou_nms, end2end=None):
    '''Median single-image inference latency, in milliseconds.

    The image is decoded once and the in-memory array is reused, so that what
    is timed is preprocessing, inference and post-processing rather than the
    file system. Passing a path instead would re-read and re-decode the PNG on
    every call, which on this dataset costs several times the inference itself
    and would make the reported latencies a measurement of disk throughput.
    '''
    import cv2

    image = cv2.imread(image_path)

    if image is None:
        raise RuntimeError(f'Could not read image for timing: {image_path}')

    def run():
        return model.predict(source=image, imgsz=imgsz, conf=conf,
                             iou=iou_nms, save=False, verbose=False,
                             end2end=end2end)

    for _ in range(LATENCY_WARMUP):
        run()

    samples = []

    for _ in range(LATENCY_RUNS):
        t0 = time.perf_counter()
        run()
        samples.append((time.perf_counter() - t0) * 1000.0)

    return float(np.median(samples)), float(np.percentile(samples, 95))


def main():
    args = parse_args()

    from ultralytics import YOLO

    tag = args.tag or args.model
    base = model_of(args.model)
    end2end = end2end_of(args.model)

    out_dir = os.path.join(paths.RESULTS_DIR, args.split, tag)
    metrics_path = os.path.join(out_dir, 'metrics.json')

    if args.skip_existing and os.path.isfile(metrics_path):
        print(f'[skip] {tag}/{args.split}: already evaluated.')
        return

    weights = args.weights or os.path.join(
        paths.RUNS_DIR, 'train', model_of(tag), 'weights', 'best.pt'
    )

    if not os.path.isfile(weights):
        raise FileNotFoundError(
            f'Weights not found: {weights}. Run train_yolo.py first.'
        )

    os.makedirs(out_dir, exist_ok=True)

    config = paths.write_dataset_config()
    model = YOLO(weights)

    # STANDARD DETECTION METRICS

    print(f'Evaluating {config_label(args.model)} on the {args.split} split ...')

    val_results = model.val(
        data=config,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        iou=IOU_NMS,
        end2end=end2end,
        plots=True,
        save_json=False,
        project=os.path.join(paths.RUNS_DIR, 'eval'),
        name=f'{tag}_{args.split}',
        exist_ok=True,
        verbose=False,
    )

    standard = {
        'map50': float(val_results.box.map50),
        'map50_95': float(val_results.box.map),
        'precision': float(val_results.box.mp),
        'recall': float(val_results.box.mr),
    }

    print(f'  mAP@0.5 = {standard["map50"]:.4f} | '
          f'mAP@0.5:0.95 = {standard["map50_95"]:.4f}')

    # BOX-LEVEL CONFUSION COUNTS AND OPERATING-POINT SWEEP

    gt = read_ground_truth(args.split, args.imgsz)

    # Predictions are generated once, at a floor below every threshold that is
    # applied afterwards. The floor is 0.001 rather than the smallest value of
    # the sweep because average precision integrates over the whole ranked
    # list, including the low-confidence tail: truncating at 0.05 caps the
    # attainable recall and understates AP by more than two points relative to
    # the framework's own figure, which evaluates down to 0.001.
    conf_floor = min(AP_CONF_FLOOR, min(CONF_SWEEP), args.conf)

    predictions, image_paths = collect_predictions(
        model, args.split, args.imgsz, conf_floor, IOU_NMS, end2end,
    )

    operating_point, detected_area, missed_area = confusion_counts(
        predictions, gt, args.conf, args.iou_match, per_image=True,
    )

    # The per-image triples are only needed to derive the interval; keeping
    # 1,711 of them in the stored metrics would bloat the file for no benefit.
    per_image_triples = operating_point.pop('per_image')
    ci = bootstrap_ci(per_image_triples)

    # Average precision needs its own interval: it is computed from a globally
    # ranked list rather than from a sum over images, so the interval derived
    # for P_D does not transfer to it, and the two cannot be compared against
    # each other without one.
    ap_ci = bootstrap_ap_ci(ap_detections(predictions, gt, args.iou_match))

    sweep = [
        confusion_counts(predictions, gt, c, args.iou_match)[0]
        for c in CONF_SWEEP
    ]

    best = max(sweep, key=lambda r: r['f1'])

    strata = area_stratified_pd(detected_area, missed_area)

    # COST

    latency, latency_p95 = measure_latency(
        model, image_paths[0], args.imgsz, args.conf, IOU_NMS, end2end,
    )

    # Model.info() only prints in this version of the framework, so the
    # counters are queried directly. GFLOPs are reported for one forward pass
    # at the evaluation resolution.
    from ultralytics.utils import torch_utils

    n_params = int(torch_utils.get_num_params(model.model))

    try:
        gflops = float(torch_utils.get_flops(model.model, imgsz=args.imgsz))
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        print(f'  [warn] GFLOPs unavailable: {type(exc).__name__}: {exc}')
        gflops = None

    metrics = {
        'model': args.model,
        'tag': tag,
        'dataset': os.path.basename(paths.dataset_root()),
        'label': config_label(args.model),
        'axis': MODELS[base]['axis'],
        'scale': MODELS[base]['scale'],
        'generation': MODELS[base]['generation'],
        'end2end': end2end,
        'split': args.split,
        'weights': os.path.relpath(weights, paths.REPO_DIR),
        'n_images': len(image_paths),
        'standard_metrics': standard,
        'operating_point': operating_point,
        'bootstrap_ci': ci,
        'bootstrap_ap': ap_ci,
        'per_image_counts': per_image_triples,
        'best_f1_operating_point': best,
        'conf_sweep': sweep,
        'area_strata': strata,
        'cost': {
            'params': n_params,
            'gflops': gflops,
            'gpu_latency_ms': latency,
            'gpu_latency_p95_ms': latency_p95,
        },
    }

    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(out_dir, 'metrics.txt'), 'w', encoding='utf-8') as f:
        f.write(f'Model: {metrics["label"]}\n')
        f.write(f'Split: {args.split} ({len(image_paths)} images, '
                f'{operating_point["n_annotations"]} annotations)\n\n')
        f.write('Standard detection metrics:\n')
        f.write(f'  mAP@0.5:      {standard["map50"]:.6f}\n')
        f.write(f'  mAP@0.5:0.95: {standard["map50_95"]:.6f}\n')
        f.write(f'  Precision:    {standard["precision"]:.6f}\n')
        f.write(f'  Recall:       {standard["recall"]:.6f}\n\n')
        f.write(f'Box-level confusion at conf={args.conf}, '
                f'IoU={args.iou_match}:\n')
        f.write(f'  TP={operating_point["tp"]}  '
                f'FP={operating_point["fp"]}  FN={operating_point["fn"]}\n')
        f.write(f'  P_D       = {100 * operating_point["pd"]:.2f}%')
        if ci:
            f.write(f'  (95% CI {100 * ci["pd_ci"][0]:.2f}--'
                    f'{100 * ci["pd_ci"][1]:.2f})')
        f.write('\n')

        f.write(f'  Precision = {100 * operating_point["precision"]:.2f}%')
        if ci:
            f.write(f'  (95% CI {100 * ci["precision_ci"][0]:.2f}--'
                    f'{100 * ci["precision_ci"][1]:.2f})')
        f.write('\n')

        f.write(f'  F1        = {100 * operating_point["f1"]:.2f}%')
        if ci:
            f.write(f'  (95% CI {100 * ci["f1_ci"][0]:.2f}--'
                    f'{100 * ci["f1_ci"][1]:.2f})')
        f.write('\n\n')
        f.write(f'Best-F1 operating point: conf={best["conf"]}, '
                f'P_D={100 * best["pd"]:.2f}%, '
                f'precision={100 * best["precision"]:.2f}%, '
                f'F1={100 * best["f1"]:.2f}%\n\n')
        f.write('P_D by annotation area:\n')

        for row in strata:
            pd_str = 'n/a' if row['pd'] is None else f'{100 * row["pd"]:.2f}%'
            f.write(f'  {row["bin"]:<7} n={row["n_annotations"]:<6} '
                    f'P_D={pd_str}\n')

        f.write(f'\nCost: params={n_params}, GFLOPs={gflops}, '
                f'latency={latency:.2f} ms (p95 {latency_p95:.2f} ms)\n')

    print(f'  P_D = {100 * operating_point["pd"]:.2f}% | '
          f'precision = {100 * operating_point["precision"]:.2f}% | '
          f'F1 = {100 * operating_point["f1"]:.2f}%')
    print(f'Saved evaluation to {out_dir}')


if __name__ == '__main__':
    main()
