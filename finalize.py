'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Post-processing of a completed benchmark queue (run_benchmark.py): every
derived result, table and figure of the paper, from the stored weights.
No training is involved. Steps, in order:

  1. select_threshold.py   matched-precision thresholds, chosen on validation
  2. analyze_failures.py   failure modes of the missed annotations
  3. analyze_snr.py        detection by SNR and by box shape
                           (results/test/snr_and_aspect.txt)
  4. paired_bootstrap.py   frame-clustered paired bootstrap of all comparisons
  5. measure_latency.py    single-session latency of the 13 configurations
  6. probe                 framework confusion matrix against the explicit
                           greedy matching, on identical weights
                           (results/protocol_probe.json)
  7. make_qualitative.py   the qualitative figure
  8. make_tables.py        tables and figures

Steps 4 and 5 use the GPU; nothing else should run on it meanwhile, or the
latencies are contaminated.

Usage:
    python finalize.py --coco <data-root>/CSRD2025/coco_annotations_hamming_test.json
    python finalize.py --only make_tables.py
'''

import argparse
import json
import os
import subprocess
import sys

import paths

# The model of the conference version, and the confusion-matrix figures that
# version reported, for the protocol probe.
PROBE_MODEL = 'yolo26m'
CONFERENCE_REPORT = {'tp': 8588, 'fp': 201, 'fn': 863,
                     'pd': 0.9087, 'precision': 0.9771}

# Frames of the qualitative figure of the paper.
QUALITATIVE_STEMS = [
    'Frame_009065_Rx_0004', 'Frame_009425_Rx_0002', 'Frame_009409_Rx_0001',
    'Frame_009965_Rx_0001', 'Frame_009272_Rx_0001', 'Frame_009188_Rx_0002',
    'Frame_009535_Rx_0001', 'Frame_009859_Rx_0001', 'Frame_009149_Rx_0001',
]


def probe_protocol(split):
    '''Compares the framework confusion matrix with explicit greedy matching.

    Both are computed from the same checkpoint, so the two protocols are
    applied to identical predictions and any difference between them is a
    property of the protocol alone.
    '''
    weights = os.path.join(
        paths.RUNS_DIR, 'train', PROBE_MODEL, 'weights', 'best.pt'
    )

    if not os.path.isfile(weights):
        print(f'[probe] {PROBE_MODEL} weights not found; skipping')
        return None

    from ultralytics import YOLO

    config = paths.write_dataset_config()
    model = YOLO(weights)

    record = {
        'model': PROBE_MODEL,
        'weights': os.path.relpath(weights, paths.REPO_DIR),
        'split': split,
        'conference_report': CONFERENCE_REPORT,
        'framework_confusion_matrix': {},
    }

    # The framework's confusion matrix is built at whatever confidence is
    # passed to val(). Both the documented default and the permissive setting
    # used by the conference-era script are probed.
    for conf in (0.001, 0.25):
        # plots=True is required, not cosmetic: the validator only updates the
        # confusion matrix when plotting is enabled, and returns an all-zero
        # matrix otherwise.
        results = model.val(
            data=config, split=split, imgsz=640, batch=16, conf=conf,
            iou=0.6, plots=True, verbose=False,
            project=os.path.join(paths.RUNS_DIR, 'protocol_probe'),
            name=f'conf{conf}', exist_ok=True,
        )

        # For single-class detection the matrix is 2x2, indexed
        # [predicted, actual] with index 1 standing for background. So
        # [0,0] is a matched detection, [0,1] a detection with no annotation
        # behind it, and [1,0] an annotation with no detection.
        cm = results.confusion_matrix.matrix
        tp, fp, fn = float(cm[0, 0]), float(cm[0, 1]), float(cm[1, 0])

        if tp + fp + fn == 0:
            print(f'  [warn] confusion matrix empty at conf={conf}; '
                  'the framework did not populate it')

        record['framework_confusion_matrix'][str(conf)] = {
            'tp': tp, 'fp': fp, 'fn': fn,
            'pd': tp / (tp + fn) if tp + fn else 0.0,
            'precision': tp / (tp + fp) if tp + fp else 0.0,
        }

    metrics_path = os.path.join(paths.RESULTS_DIR, split, PROBE_MODEL,
                                'metrics.json')

    if os.path.isfile(metrics_path):
        with open(metrics_path, encoding='utf-8') as f:
            record['greedy_matching'] = json.load(f)['operating_point']

    out = os.path.join(paths.RESULTS_DIR, 'protocol_probe.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2)

    print(f'\n[probe] written to {out}')
    print(f'  conference reported      '
          f'TP={CONFERENCE_REPORT["tp"]} FP={CONFERENCE_REPORT["fp"]} '
          f'FN={CONFERENCE_REPORT["fn"]} -> '
          f'P_D={100 * CONFERENCE_REPORT["pd"]:.2f}% '
          f'prec={100 * CONFERENCE_REPORT["precision"]:.2f}%')

    for conf, v in record['framework_confusion_matrix'].items():
        print(f'  framework CM conf={conf:<6} '
              f'TP={v["tp"]:.0f} FP={v["fp"]:.0f} FN={v["fn"]:.0f} -> '
              f'P_D={100 * v["pd"]:.2f}% prec={100 * v["precision"]:.2f}%')

    if 'greedy_matching' in record:
        g = record['greedy_matching']
        print(f'  greedy match conf={g["conf"]:<6} '
              f'TP={g["tp"]} FP={g["fp"]} FN={g["fn"]} -> '
              f'P_D={100 * g["pd"]:.2f}% prec={100 * g["precision"]:.2f}%')

    return record


def run_script(cmd, out_name=None):
    '''Runs one step in its own process; stdout goes to a file if asked.'''
    print(f'\n=== {" ".join(cmd)} ===', flush=True)

    if out_name is None:
        return subprocess.run([sys.executable] + cmd, check=False).returncode

    out = os.path.join(paths.RESULTS_DIR, 'test', out_name)
    with open(out, 'w', encoding='utf-8') as f:
        return subprocess.run([sys.executable] + cmd, stdout=f,
                              check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coco', default=None,
                        help='COCO test annotations of CSRD2025 (analyze_snr.py)')
    parser.add_argument('--only', nargs='+', default=None,
                        help='run only these steps, e.g. probe make_tables.py')
    args = parser.parse_args()

    snr_cmd = ['analyze_snr.py'] + (['--coco', args.coco] if args.coco else [])
    steps = [
        ('select_threshold.py', ['select_threshold.py'], None),
        ('analyze_failures.py', ['analyze_failures.py'], None),
        ('analyze_snr.py', snr_cmd, 'snr_and_aspect.txt'),
        ('paired_bootstrap.py', ['paired_bootstrap.py'], None),
        ('measure_latency.py', ['measure_latency.py'], None),
        ('probe', None, None),
        ('make_qualitative.py',
         ['make_qualitative.py', '--stems'] + QUALITATIVE_STEMS, None),
        ('make_tables.py', ['make_tables.py'], None),
    ]

    for name, cmd, out_name in steps:
        if args.only and name not in args.only:
            continue

        if cmd is None:
            print('\n=== matching-protocol probe ===', flush=True)
            probe_protocol('test')
            continue

        code = run_script(cmd, out_name)

        if code != 0:
            print(f'{name} failed (exit {code})')
            sys.exit(code)


if __name__ == '__main__':
    main()
