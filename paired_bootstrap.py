'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Frame-clustered, paired bootstrap of the test-set comparisons, and isolation
of the two counting rules on a common set of predictions.

Each simulated CSRD2025 frame can be observed by several receivers, so the
1711 test images come from 695 frames and are not independent. The intervals
computed here therefore resample frames, keeping all receiver observations of
a frame together, and use the same resampled frames for every detector, so
that the interval of a difference between two detectors accounts for their
pairing on a common test set. This is the appropriate basis for stating that
one detector outperforms another: the overlap of two separate intervals is
neither necessary nor sufficient for a significant difference.

Every configuration of models.py is included, that is, the eight trained
detectors plus the five YOLOv26 models in their non-maximum-suppression mode.
The bootstrapped quantities are AP@0.5, AP@0.75 and AP@0.5:0.95, from the
ranked predictions pooled over the resampled frames; the probability of
detection at the fixed confidence threshold of eval_yolo.py; and the
probability of detection at the lowest threshold whose validation precision
reaches each target of TARGETS (results/threshold_selection.json). The first
target is the operating point of the paper; the others check that its
conclusions do not hinge on that choice. The probability of detection at the
fixed threshold is also stratified by emission area and by box height.

The second part applies, to the same YOLOv26m predictions, the explicit
confidence-ordered matching of eval_yolo.py and the rule of the Ultralytics
confusion matrix (one-to-one assignment ordered by IoU, IoU strictly above a
threshold whose default is 0.45, confidence strictly above the threshold),
each at both IoU thresholds, so that the effect of the matching order and of
the IoU threshold can be separated. It then applies the explicit matching to
the predictions of the framework's own validation pass, which pads each test
image to a rectangular batch shape, so that the effect of the input on the
framework's figures is isolated as well. It also counts, per detector, the
false positives that duplicate a correctly matched box.

Only inference is run; no model is retrained. Predictions are cached under
runs/eval/ (ignored by git) so that the bootstrap can be repeated cheaply.

Usage:
    python paired_bootstrap.py
'''

import json
import os
import re
import shutil

import numpy as np

import paths
from eval_yolo import (AP_CONF_FLOOR, CONF, IOU_MATCH, IOU_NMS,
                       average_precision, ap_detections, collect_predictions,
                       confusion_counts, iou_matrix, read_ground_truth)
from models import CONFIG_ORDER, end2end_of, model_of

SPLIT = 'test'
IMGSZ = 640
AP_IOUS = np.round(np.arange(0.50, 0.96, 0.05), 2)
TARGETS = (0.90, 0.95, 0.98)
THIN_PX = 8
VALIDATOR_MODELS = ('yolo26m', 'yolo12m')
N_RESAMPLES = 1000
SEED = 0
ALPHA = 0.05

# Pairs whose difference is bootstrapped, as (A, B) for A - B.
PAIRS = [
    ('yolo26s', 'yolo26n'),
    ('yolo26m', 'yolo26s'),
    ('yolo26l', 'yolo26s'),
    ('yolo26x', 'yolo26s'),
    ('yolo26l', 'yolo26m'),
    ('yolo26x', 'yolo26m'),
    ('yolo26m', 'yolo12m'),
    ('yolo26m', 'yolo11m'),
    ('yolo26m', 'yolov8m'),
    ('yolo12m', 'yolo11m'),
    ('yolo12m', 'yolov8m'),
    ('yolov8m', 'yolo11m'),
    # The two inference modes of the same YOLOv26 weights.
    ('yolo26n_nms', 'yolo26n'),
    ('yolo26s_nms', 'yolo26s'),
    ('yolo26m_nms', 'yolo26m'),
    ('yolo26l_nms', 'yolo26l'),
    ('yolo26x_nms', 'yolo26x'),
    # The model-size axis in the non-maximum-suppression mode.
    ('yolo26s_nms', 'yolo26n_nms'),
    ('yolo26m_nms', 'yolo26s_nms'),
    ('yolo26l_nms', 'yolo26s_nms'),
    ('yolo26x_nms', 'yolo26s_nms'),
    ('yolo26l_nms', 'yolo26m_nms'),
    ('yolo26x_nms', 'yolo26m_nms'),
    # The generation axis in the non-maximum-suppression mode.
    ('yolo26m_nms', 'yolo12m'),
    ('yolo26m_nms', 'yolo11m'),
    ('yolo26m_nms', 'yolov8m'),
]

PROTOCOL_MODEL = 'yolo26m'

CACHE_DIR = os.path.join(paths.RUNS_DIR, 'eval', 'cached_predictions')
OUT_PATH = os.path.join(paths.REPO_DIR, 'results', 'test', 'paired_bootstrap.json')


def cached_predictions(name):
    '''Test-set predictions of one detector, generated once and cached.'''
    path = os.path.join(CACHE_DIR, f'{name}_{SPLIT}.npz')

    if os.path.isfile(path):
        data = np.load(path, allow_pickle=True)
        return data['predictions'].item()

    from ultralytics import YOLO

    weights = os.path.join(paths.RUNS_DIR, 'train', model_of(name),
                           'weights', 'best.pt')
    print(f'Inference: {name} ({weights})', flush=True)
    predictions, _ = collect_predictions(
        YOLO(weights), SPLIT, IMGSZ, AP_CONF_FLOOR, IOU_NMS, end2end_of(name),
    )

    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(path, predictions=np.array(predictions, dtype=object))

    return predictions


def frame_of(stem):
    return re.match(r'(Frame_\d+)', stem).group(1)


def ultralytics_counts(predictions, gt, conf_thr, iou_thr):
    '''Counts under the rule of the Ultralytics confusion matrix.

    Pairs with IoU strictly above iou_thr are sorted by IoU and made unique,
    first per prediction and then per annotation, which yields a one-to-one
    assignment ordered by IoU rather than by confidence. Predictions are kept
    when their confidence is strictly above conf_thr.
    '''
    tp = fp = fn = 0

    for stem, gt_boxes in gt.items():
        boxes, conf = predictions.get(stem, (np.zeros((0, 4)), np.zeros(0)))
        keep = conf > conf_thr
        boxes = boxes[keep]

        if len(gt_boxes) == 0:
            fp += len(boxes)
            continue

        if len(boxes) == 0:
            fn += len(gt_boxes)
            continue

        iou = iou_matrix(gt_boxes, boxes)
        gi, pi = np.where(iou > iou_thr)
        matches = np.stack([gi, pi, iou[gi, pi]], 1) if len(gi) else np.zeros((0, 3))

        if len(matches) > 1:
            matches = matches[matches[:, 2].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[matches[:, 2].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]

        n_match = len(matches)
        tp += n_match
        fn += len(gt_boxes) - n_match
        fp += len(boxes) - n_match

    n_gt, n_pred = tp + fn, tp + fp

    return {
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn),
        'n_predictions': int(n_pred),
        'pd': tp / n_gt, 'precision': tp / n_pred,
    }


def explicit_counts(predictions, gt, conf_thr, iou_thr):
    '''Greedy confidence-ordered matching of eval_yolo.py, per image.

    Returns per-image arrays of TP, FP and FN, and the number of false
    positives whose box overlaps a correctly matched box of the same image at
    IoU >= iou_thr, that is, duplicate detections of a found emission.
    '''
    tp, fp, fn, dup = [], [], [], 0

    for stem, gt_boxes in gt.items():
        boxes, conf = predictions.get(stem, (np.zeros((0, 4)), np.zeros(0)))
        keep = conf >= conf_thr
        order = np.argsort(-conf[keep])
        boxes = boxes[keep][order]
        ious = iou_matrix(boxes, gt_boxes)
        taken = np.zeros(len(gt_boxes), dtype=bool)
        hit = np.zeros(len(boxes), dtype=bool)

        for p in range(len(boxes)):
            if len(gt_boxes) == 0:
                break
            cand = ious[p].copy()
            cand[taken] = -1.0
            best = int(np.argmax(cand))
            if cand[best] >= iou_thr:
                taken[best] = True
                hit[p] = True

        if hit.any() and (~hit).any():
            dup += int((iou_matrix(boxes[~hit], boxes[hit]).max(axis=1)
                        >= iou_thr).sum())

        tp.append(int(hit.sum()))
        fp.append(int((~hit).sum()))
        fn.append(int((~taken).sum()))

    return np.array(tp), np.array(fp), np.array(fn), dup


def validator_predictions(name):
    '''Predictions of the framework's validation pass, at confidence 0.25.'''
    from ultralytics import YOLO

    weights = os.path.join(paths.RUNS_DIR, 'train', name, 'weights', 'best.pt')
    out = os.path.join(paths.RUNS_DIR, 'eval', 'validator_pass')
    # The framework appends to existing label files, so the predictions of an
    # earlier pass would otherwise be read again alongside the new ones.
    shutil.rmtree(os.path.join(out, name), ignore_errors=True)
    YOLO(weights).val(
        data=paths.write_dataset_config(), split=SPLIT, imgsz=IMGSZ, batch=16,
        conf=CONF, iou=IOU_NMS, plots=False, save_txt=True, save_conf=True,
        project=out, name=name, exist_ok=True, verbose=False,
    )
    predictions = {}
    for stem in read_ground_truth(SPLIT, IMGSZ):
        path = os.path.join(out, name, 'labels', stem + '.txt')
        rows = np.loadtxt(path, ndmin=2) if os.path.isfile(path) else np.zeros((0, 6))
        if len(rows) == 0:
            predictions[stem] = (np.zeros((0, 4)), np.zeros(0))
            continue
        x, y, w, h = (rows[:, 1:5] * IMGSZ).T
        predictions[stem] = (np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1),
                             rows[:, 5])
    return predictions


def annotation_hits(predictions, gt, conf_thr, iou_thr):
    '''Per-annotation detection flag and box, in the order of gt.

    Uses the greedy confidence-ordered matching of explicit_counts, so the
    flags add up to the true positives reported there.
    '''
    hits, boxes = [], []
    for stem, gt_boxes in gt.items():
        pb, pc = predictions.get(stem, (np.zeros((0, 4)), np.zeros(0)))
        keep = pc >= conf_thr
        pb = pb[keep][np.argsort(-pc[keep])]
        ious = iou_matrix(pb, gt_boxes)
        taken = np.zeros(len(gt_boxes), dtype=bool)
        for p in range(len(pb)):
            if len(gt_boxes) == 0:
                break
            cand = ious[p].copy()
            cand[taken] = -1.0
            best = int(np.argmax(cand))
            if cand[best] >= iou_thr:
                taken[best] = True
        hits.append(taken)
        boxes.append(np.asarray(gt_boxes).reshape(-1, 4))
    return np.concatenate(hits), np.concatenate(boxes)


def strata(predictions, gt):
    '''P_D at CONF by COCO area bin and by box height below THIN_PX.'''
    from eval_yolo import AREA_BINS
    hit, box = annotation_hits(predictions, gt, CONF, IOU_MATCH)
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    area = w * h
    out = {'area': {}}
    for name, lo, hi in AREA_BINS:
        m = (area >= lo) & (area < hi)
        out['area'][name] = {'n': int(m.sum()), 'pd': float(hit[m].mean())}
    thin = h < THIN_PX
    out['thin'] = {
        'height_px': THIN_PX,
        'n': int(thin.sum()),
        'pd_thin': float(hit[thin].mean()),
        'pd_other': float(hit[~thin].mean()),
        'share_of_misses': float((~hit & thin).sum() / max((~hit).sum(), 1)),
    }
    return out


def matched_thresholds(target):
    '''Per configuration, the lowest validation threshold reaching target.'''
    path = os.path.join(paths.RESULTS_DIR, 'threshold_selection.json')
    if not os.path.isfile(path):
        return {}
    with open(path, encoding='utf-8') as f:
        sweeps = json.load(f)['val_sweeps']
    out = {}
    for model, sweep in sweeps.items():
        feasible = [float(c) for c, v in sweep.items()
                    if v['precision'] >= target]
        if feasible:
            out[model] = min(feasible)
    return out


def percentile_ci(samples):
    lo, hi = 100 * ALPHA / 2, 100 * (1 - ALPHA / 2)
    return [float(np.percentile(samples, lo)), float(np.percentile(samples, hi))]


def main():
    gt = read_ground_truth(SPLIT, IMGSZ)
    stems = list(gt.keys())
    frames = np.array([frame_of(s) for s in stems])
    unique_frames, frame_idx = np.unique(frames, return_inverse=True)
    n_frames = len(unique_frames)

    print(f'{len(stems)} test images from {n_frames} frames')

    rng = np.random.default_rng(SEED)
    resamples = rng.integers(0, n_frames, size=(N_RESAMPLES, n_frames))

    samples = {}
    point = {}
    predictions_of = {}
    thresholds = {t: matched_thresholds(t) for t in TARGETS}

    for name in CONFIG_ORDER:
        predictions = cached_predictions(name)
        predictions_of[name] = predictions

        # Per-frame ranked detections for AP at each IoU threshold.
        ap_point, ap_s = {}, {}
        for iou_thr in AP_IOUS:
            per_image = ap_detections(predictions, gt, iou_thr)
            f_scores = [[] for _ in range(n_frames)]
            f_flags = [[] for _ in range(n_frames)]
            f_gt = np.zeros(n_frames)
            for i, d in enumerate(per_image):
                f = frame_idx[i]
                f_scores[f].append(np.asarray(d['scores']))
                f_flags[f].append(np.asarray(d['tp']))
                f_gt[f] += d['n_gt']
            f_scores = [np.concatenate(x) for x in f_scores]
            f_flags = [np.concatenate(x) for x in f_flags]
            ap_point[iou_thr] = average_precision(
                np.concatenate(f_scores), np.concatenate(f_flags), int(f_gt.sum()))
            ap_s[iou_thr] = np.array([
                average_precision(np.concatenate([f_scores[j] for j in idx]),
                                  np.concatenate([f_flags[j] for j in idx]),
                                  int(f_gt[idx].sum()))
                for idx in resamples])

        # Per-frame counts for PD, at the fixed and at the matched threshold.
        def pd_samples(conf_thr):
            tp, fp, fn, dup = explicit_counts(predictions, gt, conf_thr, IOU_MATCH)
            f_tp = np.bincount(frame_idx, weights=tp, minlength=n_frames)
            f_fn = np.bincount(frame_idx, weights=fn, minlength=n_frames)
            s_tp, s_fn = f_tp[resamples].sum(1), f_fn[resamples].sum(1)
            return (tp.sum() / (tp.sum() + fn.sum()), s_tp / (s_tp + s_fn),
                    int(tp.sum()), int(fp.sum()), int(fn.sum()), dup)

        pd_point, pd_s, tp, fp, fn, dup = pd_samples(CONF)

        samples[name] = {
            'ap50': ap_s[0.5], 'ap75': ap_s[0.75],
            'ap50_95': np.mean([ap_s[t] for t in AP_IOUS], axis=0),
            'pd': pd_s,
        }
        point[name] = {
            'ap50': ap_point[0.5], 'ap75': ap_point[0.75],
            'ap50_95': float(np.mean([ap_point[t] for t in AP_IOUS])),
            'pd': pd_point, 'tp': tp, 'fp': fp, 'fn': fn,
            'duplicate_fp': dup,
            'strata': strata(predictions, gt),
        }

        # The first target is stored under the plain keys, the others with
        # the target as a suffix, e.g. pd_matched_95.
        for i, target in enumerate(TARGETS):
            if name not in thresholds[target]:
                continue
            key = '' if i == 0 else f'_{round(100 * target)}'
            conf = thresholds[target][name]
            pdm_point, pdm_s, mtp, mfp, mfn, mdup = pd_samples(conf)
            samples[name]['pd_matched' + key] = pdm_s
            point[name].update({'pd_matched' + key: pdm_point,
                                'matched_conf' + key: conf,
                                'matched_precision' + key: mtp / (mtp + mfp),
                                'matched_counts' + key: {'tp': mtp, 'fp': mfp,
                                                         'fn': mfn, 'dup': mdup}})

        print(f'  {name}: AP@0.5 {100 * point[name]["ap50"]:.2f} '
              f'AP@0.75 {100 * point[name]["ap75"]:.2f} '
              f'AP@0.5:0.95 {100 * point[name]["ap50_95"]:.2f} | '
              f'PD {100 * pd_point:.2f} | duplicates {dup} of {fp} FP', flush=True)

    record = {
        'split': SPLIT,
        'n_images': len(stems),
        'n_frames': int(n_frames),
        'resampling_unit': 'simulated frame (all receiver observations together)',
        'n_resamples': N_RESAMPLES,
        'alpha': ALPHA,
        'pd_conf': CONF,
        'iou_match': IOU_MATCH,
        'ap_ious': [float(t) for t in AP_IOUS],
        'target_precision': TARGETS[0],
        'robustness_targets': list(TARGETS[1:]),
        'models': {},
        'differences': [],
    }

    for name in CONFIG_ORDER:
        record['models'][name] = {
            **point[name],
            **{f'{k}_ci': percentile_ci(v) for k, v in samples[name].items()},
        }

    print('Paired differences (A - B), percentage points:')

    for a, b in PAIRS:
        entry = {'a': a, 'b': b}

        for metric in samples[a]:
            if metric not in samples[b]:
                continue
            diff = samples[a][metric] - samples[b][metric]
            entry[metric] = point[a][metric] - point[b][metric]
            entry[f'{metric}_ci'] = percentile_ci(diff)

        record['differences'].append(entry)
        print(f'  {a} - {b}: '
              f'AP {100 * entry["ap50"]:+.2f} {np.round(100 * np.array(entry["ap50_ci"]), 2)} | '
              f'PD {100 * entry["pd"]:+.2f} {np.round(100 * np.array(entry["pd_ci"]), 2)}')

    # COUNTING RULES ON A COMMON SET OF PREDICTIONS

    predictions = predictions_of[PROTOCOL_MODEL]
    protocols = {}

    for iou_thr in (0.45, 0.5):
        explicit, _, _ = confusion_counts(predictions, gt, CONF, iou_thr)
        protocols[f'confidence_ordered_iou{iou_thr}'] = {
            k: explicit[k] for k in ('tp', 'fp', 'fn', 'n_predictions', 'pd', 'precision')
        }
        protocols[f'iou_ordered_iou{iou_thr}'] = ultralytics_counts(
            predictions, gt, CONF, iou_thr,
        )

    record['counting_rules'] = {
        'model': PROTOCOL_MODEL,
        'conf': CONF,
        'note': ('All four rules are applied to the same predictions. '
                 'iou_ordered_iou0.45 is the rule of the Ultralytics confusion '
                 'matrix; confidence_ordered_iou0.5 is the protocol of the paper.'),
        'rules': protocols,
    }

    record['validator_pass'] = {}
    for name in VALIDATOR_MODELS:
        vp = validator_predictions(name)
        entry = {}
        for iou_thr in (0.45, 0.5):
            tp, fp, fn, _ = explicit_counts(vp, gt, CONF, iou_thr)
            entry[f'iou{iou_thr}'] = {'tp': int(tp.sum()), 'fp': int(fp.sum()),
                                      'fn': int(fn.sum())}
        record['validator_pass'][name] = entry
        print(f'  validator pass, {name}: {entry}')

    print(f'Counting rules on the same {PROTOCOL_MODEL} predictions:')
    for k, v in protocols.items():
        print(f'  {k}: TP {v["tp"]} FP {v["fp"]} FN {v["fn"]} '
              f'PD {100 * v["pd"]:.2f} P {100 * v["precision"]:.2f}')

    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2)

    print(f'Written to {OUT_PATH}')


if __name__ == '__main__':
    main()
