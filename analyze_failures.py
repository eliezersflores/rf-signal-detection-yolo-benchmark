'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Classifies the missed annotations of a detector by failure mode, stratified by
emission area.

The area-stratified probability of detection reported by eval_yolo.py shows
which emissions are missed but not why. This script answers the follow-up
question, distinguishing three situations for every annotation that the
matching procedure left unmatched:

  complete miss        no predicted box overlaps the annotation at all, above a
                       negligible intersection-over-union. The detector did not
                       respond to the emission.

  localization failure some box overlaps the annotation but does not reach the
                       matching threshold. The detector responded, but the
                       predicted extent is wrong.

  merged detection     the box that best covers the annotation was already
                       matched to a different annotation. Two emissions were
                       recovered as one.

The distinction matters because the three imply different remedies. A complete
miss is a sensitivity problem; a localization failure is a regression problem;
a merged detection is an instance-separation problem. On this dataset the
medium area bin turns out to be dominated by complete misses, which rules out
the instance-separation explanation that its position in the area ranking might
otherwise suggest.

Usage:
    python analyze_failures.py --model yolo26m
    python analyze_failures.py --model yolo26m yolo26n --split test

Results are written to results/<split>/failure_modes.json.
'''

import argparse
import json
import os

import numpy as np

import eval_yolo as ey
import paths
from models import MODEL_ORDER

# An annotation is considered untouched when no prediction reaches this
# intersection-over-union with it. The value is deliberately small: the
# question is whether the detector responded at all, not whether it responded
# well.
TOUCH_IOU = 0.05


def classify_failures(predictions, gt, conf_thr, iou_thr):
    '''Counts missed annotations by failure mode within each area bin.'''
    stats = {
        name: {'annotations': 0, 'missed': 0, 'complete_miss': 0,
               'localization_failure': 0, 'merged_detection': 0}
        for name, _, _ in ey.AREA_BINS
    }

    for stem, gt_boxes in gt.items():
        if len(gt_boxes) == 0:
            continue

        pred_boxes, pred_conf = predictions.get(
            stem, (np.zeros((0, 4)), np.zeros(0))
        )

        keep = pred_conf >= conf_thr
        pred_boxes = pred_boxes[keep]
        pred_conf = pred_conf[keep]

        order = np.argsort(-pred_conf)
        pred_boxes = pred_boxes[order]

        ious = ey.iou_matrix(pred_boxes, gt_boxes)

        # Replay the same greedy assignment that eval_yolo.py performs, while
        # recording which prediction claimed each annotation.
        taken = np.zeros(len(gt_boxes), dtype=bool)
        owner = -np.ones(len(gt_boxes), dtype=int)

        for p in range(len(pred_boxes)):
            candidates = ious[p].copy()
            candidates[taken] = -1.0
            best = int(np.argmax(candidates))

            if candidates[best] >= iou_thr:
                taken[best] = True
                owner[best] = p

        areas = (
            (gt_boxes[:, 2] - gt_boxes[:, 0])
            * (gt_boxes[:, 3] - gt_boxes[:, 1])
        )

        matched_predictions = set(owner[owner >= 0].tolist())

        for j in range(len(gt_boxes)):
            name = next(n for n, lo, hi in ey.AREA_BINS if lo <= areas[j] < hi)
            stats[name]['annotations'] += 1

            if taken[j]:
                continue

            stats[name]['missed'] += 1

            if len(pred_boxes) == 0 or ious[:, j].max() < TOUCH_IOU:
                stats[name]['complete_miss'] += 1
                continue

            best = int(np.argmax(ious[:, j]))

            if best in matched_predictions:
                stats[name]['merged_detection'] += 1
            else:
                stats[name]['localization_failure'] += 1

    for s in stats.values():
        missed = max(s['missed'], 1)
        s['complete_miss_share'] = s['complete_miss'] / missed
        s['localization_failure_share'] = s['localization_failure'] / missed
        s['merged_detection_share'] = s['merged_detection'] / missed

    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', nargs='+', choices=MODEL_ORDER,
                        default=['yolo26m'])
    parser.add_argument('--split', default='test', choices=['val', 'test'])
    parser.add_argument('--conf', type=float, default=ey.CONF)
    parser.add_argument('--iou-match', type=float, default=ey.IOU_MATCH)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()

    from ultralytics import YOLO

    gt = ey.read_ground_truth(args.split, args.imgsz)
    out = {}

    for model_name in args.model:
        weights = os.path.join(
            paths.RUNS_DIR, 'train', model_name, 'weights', 'best.pt'
        )

        if not os.path.isfile(weights):
            print(f'[skip] {model_name}: weights not found')
            continue

        print(f'Analyzing {model_name} ...', flush=True)

        model = YOLO(weights)
        predictions, _ = ey.collect_predictions(
            model, args.split, args.imgsz, args.conf, ey.IOU_NMS,
        )

        stats = classify_failures(predictions, gt, args.conf, args.iou_match)
        out[model_name] = stats

        print(f'  {"bin":<8}{"ann.":>7}{"missed":>8}'
              f'{"complete":>11}{"localiz.":>11}{"merged":>10}')

        for name, _, _ in ey.AREA_BINS:
            s = stats[name]
            print(f'  {name:<8}{s["annotations"]:>7}{s["missed"]:>8}'
                  f'{s["complete_miss"]:>6} ({100 * s["complete_miss_share"]:4.1f}%)'
                  f'{s["localization_failure"]:>5} ({100 * s["localization_failure_share"]:4.1f}%)'
                  f'{s["merged_detection"]:>4} ({100 * s["merged_detection_share"]:4.1f}%)')

    out_dir = os.path.join(paths.RESULTS_DIR, args.split)
    os.makedirs(out_dir, exist_ok=True)

    path = os.path.join(out_dir, 'failure_modes.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({
            'conf': args.conf,
            'iou_match': args.iou_match,
            'touch_iou': TOUCH_IOU,
            'models': out,
        }, f, indent=2)

    print(f'\nSaved to {path}')


if __name__ == '__main__':
    main()
