'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Selects the confidence threshold at which the box-level operating point is
reported, using the validation subset only, and compares the two ways of
doing it.

Reporting a probability of detection and a precision requires fixing a
confidence threshold. Taking that threshold from a software default is
arbitrary, and taking it from the test set would tune a parameter on the data
being reported. Both are avoided here: the threshold is chosen on the
validation subset, and only then applied to the test subset.

Two selection rules are evaluated:

  per-model  each detector uses the threshold that maximizes its own F1 on
             the validation subset. This is what a deployment would do, and it
             shows what each detector delivers when tuned.

  common     every detector uses a single threshold, the one maximizing the
             mean F1 across detectors on the validation subset. All detectors
             are then reported at the same point of their curves.

The script reports the test-set consequences of both, so that the choice can
be made on evidence rather than on principle alone.

Usage:
    python select_threshold.py
    python select_threshold.py --model yolo26m yolo26s

Results are written to results/threshold_selection.json.
'''

import argparse
import json
import os

import numpy as np

import eval_yolo as ey
import paths
from models import CONFIG_ORDER, end2end_of, model_of

# Grid searched on the validation subset. Finer than the coarse sweep stored
# by eval_yolo.py, since here the grid determines a reported number rather
# than merely sketching a curve. The grid starts at 0.01 because, in the
# non-maximum-suppression mode of YOLOv26, a precision target of 90% is already
# met below 0.05, and a grid truncated there would not return the lowest
# threshold that satisfies the target.
GRID = np.round(np.arange(0.01, 0.91, 0.01), 2)


def sweep(predictions, gt, grid, iou_thr):
    '''F1, P_D and precision at every threshold of the grid.'''
    out = {}

    for conf in grid:
        rec, _, _ = ey.confusion_counts(predictions, gt, float(conf), iou_thr)
        out[float(conf)] = {
            'pd': rec['pd'],
            'precision': rec['precision'],
            'f1': rec['f1'],
        }

    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', nargs='+', choices=CONFIG_ORDER,
                        default=CONFIG_ORDER)
    parser.add_argument('--iou-match', type=float, default=ey.IOU_MATCH)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--reference-conf', type=float, default=0.25,
                        help='Threshold currently used in the paper.')
    args = parser.parse_args()

    from ultralytics import YOLO

    gt_val = ey.read_ground_truth('val', args.imgsz)
    gt_test = ey.read_ground_truth('test', args.imgsz)

    val_sweeps = {}
    test_sweeps = {}

    for name in args.model:
        weights = os.path.join(paths.RUNS_DIR, 'train', model_of(name),
                               'weights', 'best.pt')

        if not os.path.isfile(weights):
            print(f'[skip] {name}: weights not found')
            continue

        print(f'Sweeping {name} ...', flush=True)
        model = YOLO(weights)

        floor = float(GRID.min())

        preds_val, _ = ey.collect_predictions(
            model, 'val', args.imgsz, floor, ey.IOU_NMS, end2end_of(name),
        )
        preds_test, _ = ey.collect_predictions(
            model, 'test', args.imgsz, floor, ey.IOU_NMS, end2end_of(name),
        )

        val_sweeps[name] = sweep(preds_val, gt_val, GRID, args.iou_match)
        test_sweeps[name] = sweep(preds_test, gt_test, GRID, args.iou_match)

    if not val_sweeps:
        raise SystemExit('No models evaluated.')

    names = list(val_sweeps)

    # Rule 1: each model takes its own validation-optimal threshold.
    per_model = {
        n: max(val_sweeps[n], key=lambda c: val_sweeps[n][c]['f1'])
        for n in names
    }

    # Rule 2: one threshold for all, maximizing the mean validation F1.
    mean_f1 = {
        float(c): float(np.mean([val_sweeps[n][float(c)]['f1'] for n in names]))
        for c in GRID
    }
    common = max(mean_f1, key=mean_f1.get)

    print(f'\nCommon threshold selected on validation: {common}')
    print('Per-model thresholds selected on validation: '
          + ', '.join(f'{n}={per_model[n]}' for n in names))

    header = (f'\n{"model":<10}' + f'{"ref " + str(args.reference_conf):>22}'
              + f'{"per-model (val)":>26}' + f'{"common (val)":>24}')
    print(header)
    print(f'{"":<10}' + f'{"P_D":>7}{"prec":>7}{"F1":>8}'
          + f'{"conf":>7}{"P_D":>7}{"prec":>7}{"F1":>7}'
          + f'{"P_D":>8}{"prec":>8}{"F1":>8}')

    rows = {}

    for n in names:
        ref = test_sweeps[n][args.reference_conf]
        pm = test_sweeps[n][per_model[n]]
        cm = test_sweeps[n][common]

        rows[n] = {
            'reference': {'conf': args.reference_conf, **ref},
            'per_model': {'conf': per_model[n], **pm},
            'common': {'conf': common, **cm},
            'val_threshold_per_model': per_model[n],
        }

        print(f'{n:<10}'
              f'{100 * ref["pd"]:>7.2f}{100 * ref["precision"]:>7.2f}{100 * ref["f1"]:>8.2f}'
              f'{per_model[n]:>7}{100 * pm["pd"]:>7.2f}{100 * pm["precision"]:>7.2f}{100 * pm["f1"]:>7.2f}'
              f'{100 * cm["pd"]:>8.2f}{100 * cm["precision"]:>8.2f}{100 * cm["f1"]:>8.2f}')

    # Does the ranking change between rules? That is the question that decides
    # whether the choice is cosmetic or consequential.
    def ranking(key, metric):
        return [n for n in sorted(names, key=lambda m: -rows[m][key][metric])]

    print('\nRanking by precision:')
    for key in ('reference', 'per_model', 'common'):
        print(f'  {key:<10} ' + ' > '.join(ranking(key, 'precision')))

    print('Ranking by P_D:')
    for key in ('reference', 'per_model', 'common'):
        print(f'  {key:<10} ' + ' > '.join(ranking(key, 'pd')))

    print('Ranking by F1:')
    for key in ('reference', 'per_model', 'common'):
        print(f'  {key:<10} ' + ' > '.join(ranking(key, 'f1')))

    out = {
        'grid': [float(c) for c in GRID],
        'val_sweeps': val_sweeps,
        'test_sweeps': test_sweeps,
        'iou_match': args.iou_match,
        'reference_conf': args.reference_conf,
        'common_threshold': common,
        'per_model_threshold': per_model,
        'test_results': rows,
        'validation_mean_f1': mean_f1,
    }

    path = os.path.join(paths.RESULTS_DIR, 'threshold_selection.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    print(f'\nSaved to {path}')


if __name__ == '__main__':
    main()
