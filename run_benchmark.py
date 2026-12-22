'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Driver that fine-tunes and evaluates every detector of the benchmark.

Each model runs in its own subprocess, sequentially. Sequential execution is
required rather than merely convenient: the models are compared on measured
latency as well as on detection performance, and concurrent runs would
contaminate those measurements. Running in separate processes also means the
CUDA context of one model is fully released before the next starts, and a
failure in one model does not abort the queue.

Models are queued from the cheapest to the most expensive, so that partial
results are already usable if the queue has to be interrupted. Once a YOLOv26
model is trained, its second inference mode (one-to-many head with NMS,
configuration <model>_nms) is evaluated from the same weights; it needs no
training of its own.

Latencies stored by eval_yolo.py come from the run of each model. The paper
reports instead the single-session measurement of measure_latency.py, which
finalize.py runs after the queue.

Usage:
    python run_benchmark.py                        # whole benchmark
    python run_benchmark.py --model yolo26n yolo26s
    python run_benchmark.py --epochs 3             # quick probe
'''

import argparse
import os
import subprocess
import sys
import time

import paths
from models import DUAL_HEAD, MODEL_ORDER, NMS_SUFFIX


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--model', nargs='+', choices=MODEL_ORDER, default=MODEL_ORDER)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--split', default='test', choices=['val', 'test'])
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--train-only', action='store_true')
    parser.add_argument('--log-dir', default=None)

    return parser.parse_args()


def run_step(cmd, log_path):
    with open(log_path, 'w', encoding='utf-8') as log:
        proc = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    return proc.returncode


def main():
    args = parse_args()

    log_dir = args.log_dir or os.path.join(paths.RESULTS_DIR, 'logs')
    os.makedirs(log_dir, exist_ok=True)

    print(f'Benchmark queue: {", ".join(args.model)}\n', flush=True)

    failures = []
    t_start = time.perf_counter()

    for i, model in enumerate(args.model, start=1):
        print(f'[{i}/{len(args.model)}] {model}', flush=True)
        t0 = time.perf_counter()

        train_cmd = [sys.executable, 'train_yolo.py', '--model', model]
        if args.epochs is not None:
            train_cmd += ['--epochs', str(args.epochs)]
        if not args.force:
            train_cmd.append('--skip-existing')

        code = run_step(train_cmd, os.path.join(log_dir, f'{model}_train.log'))

        if code != 0:
            print(f'    FAILED training (exit {code})', flush=True)
            failures.append((model, 'train'))
            continue

        print(f'    training ok ({(time.perf_counter() - t0) / 3600:.2f} h)',
              flush=True)

        if args.train_only:
            continue

        configs = [model] + ([model + NMS_SUFFIX] if model in DUAL_HEAD else [])

        for config in configs:
            eval_cmd = [
                sys.executable, 'eval_yolo.py',
                '--model', config, '--split', args.split,
            ]
            if not args.force:
                eval_cmd.append('--skip-existing')

            code = run_step(eval_cmd, os.path.join(log_dir, f'{config}_eval.log'))

            if code != 0:
                print(f'    FAILED evaluation of {config} (exit {code})', flush=True)
                failures.append((config, 'eval'))
                continue

            print(f'    evaluation ok ({config})', flush=True)
        print(f'    total: {(time.perf_counter() - t0) / 3600:.2f} h', flush=True)

    print(f'\nQueue finished in {(time.perf_counter() - t_start) / 3600:.2f} h',
          flush=True)

    if failures:
        print(f'{len(failures)} failure(s): '
              + ', '.join(f'{m}/{s}' for m, s in failures))
        print(f'Logs in {log_dir}')
        sys.exit(1)

    print('All models completed.')


if __name__ == '__main__':
    main()
