'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Fine-tunes one detector of the registry on the CSRD2025 spectrogram dataset.

The training recipe is the one of the conference paper and is held fixed for
every model of the benchmark: 100 epochs, batch size 16, AdamW with an initial
learning rate of 0.001, automatic mixed precision disabled, and mosaic and
mixup augmentation with factors 1.0 and 0.1. Holding the recipe fixed is what
makes the comparison across scales and generations interpretable; the
alternative, tuning each model separately, would confound architecture with
hyperparameter search budget.

Mixed precision is left disabled to match the conference-paper setup, at a
substantial cost in wall-clock time. It is exposed as --amp for anyone who
prefers the faster path.

Usage:
    python train_yolo.py --model yolo26m
    python train_yolo.py --model yolo26x --epochs 100
'''

import argparse
import json
import os
import time

import paths
from models import MODEL_ORDER, MODELS, checkpoint_of

# TRAINING RECIPE (conference-paper settings)

EPOCHS = 100
BATCH = 16
IMGSZ = 640
OPTIMIZER = 'AdamW'
LR0 = 0.001
MOSAIC = 1.0
MIXUP = 0.1
AMP = False

# Fixed seed so that the augmentation stream and the weight initialization of
# the detection head are the same for every model of the benchmark.
SEED = 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--model', required=True, choices=MODEL_ORDER)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--imgsz', type=int, default=IMGSZ)
    parser.add_argument(
        '--amp',
        action='store_true',
        help='Enable automatic mixed precision (disabled by default, as in '
             'the conference paper).',
    )
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='Return immediately if best.pt for this model already exists.',
    )
    parser.add_argument(
        '--tag',
        default=None,
        help='Override the run name (defaults to the model key).',
    )

    return parser.parse_args()


def main():
    args = parse_args()

    from ultralytics import YOLO

    tag = args.tag or args.model
    run_dir = os.path.join(paths.RUNS_DIR, 'train', tag)
    best_path = os.path.join(run_dir, 'weights', 'best.pt')
    last_path = os.path.join(run_dir, 'weights', 'last.pt')
    summary_path = os.path.join(run_dir, 'train_summary.json')

    # A run is complete only once its summary exists: best.pt and last.pt are
    # written after every epoch. With --skip-existing, a run that was
    # interrupted (power loss, reboot) is resumed from last.pt instead of
    # being skipped or restarted.
    if args.skip_existing and os.path.isfile(summary_path):
        print(f'[skip] {tag}: {summary_path} already exists.')
        return

    resume = args.skip_existing and os.path.isfile(last_path)
    prior_seconds = elapsed_seconds(run_dir) if resume else 0.0

    config = paths.write_dataset_config()

    for cache in paths.clear_label_caches():
        print(f'Removed stale label cache: {cache}')

    os.makedirs(paths.WEIGHTS_DIR, exist_ok=True)

    # Ultralytics downloads the checkpoint on first use and places it in the
    # current working directory, so the download is anchored to weights/.
    checkpoint = checkpoint_of(args.model)
    local_checkpoint = os.path.join(paths.WEIGHTS_DIR, checkpoint)

    if resume:
        epochs_done = completed_epochs(run_dir)
        print(f'[resume] {tag}: {epochs_done} epochs done, '
              f'{prior_seconds / 3600:.2f} h so far.')
        if epochs_done >= args.epochs:
            write_summary(args, checkpoint, prior_seconds, best_path,
                          summary_path, resumed=True)
            return
        t0 = time.perf_counter()
        YOLO(last_path).train(resume=True)
        write_summary(args, checkpoint,
                      prior_seconds + time.perf_counter() - t0,
                      best_path, summary_path, resumed=True)
        return

    model = YOLO(local_checkpoint if os.path.isfile(local_checkpoint) else checkpoint)

    print(f'Model: {MODELS[args.model]["label"]} ({checkpoint})')
    print(f'Dataset config: {config}')
    print(f'Epochs: {args.epochs} | batch: {args.batch} | imgsz: {args.imgsz} | '
          f'amp: {args.amp}')

    t0 = time.perf_counter()

    model.train(
        data=config,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer=OPTIMIZER,
        lr0=LR0,
        amp=args.amp,
        mosaic=MOSAIC,
        mixup=MIXUP,
        seed=SEED,
        deterministic=True,
        project=os.path.join(paths.RUNS_DIR, 'train'),
        name=tag,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    write_summary(args, checkpoint, time.perf_counter() - t0, best_path,
                  summary_path, resumed=False)


def completed_epochs(run_dir):
    '''Number of epochs logged in results.csv.'''
    path = os.path.join(run_dir, 'results.csv')
    if not os.path.isfile(path):
        return 0
    with open(path, encoding='utf-8') as f:
        return max(0, sum(1 for line in f if line.strip()) - 1)


def elapsed_seconds(run_dir):
    '''Training time logged at the last completed epoch (results.csv).'''
    path = os.path.join(run_dir, 'results.csv')
    if not os.path.isfile(path):
        return 0.0
    with open(path, encoding='utf-8') as f:
        rows = [line.split(',') for line in f if line.strip()]
    if len(rows) < 2:
        return 0.0
    return float(rows[-1][rows[0].index('time')])


def write_summary(args, checkpoint, train_seconds, best_path, summary_path,
                  resumed):
    summary = {
        'model': args.model,
        'label': MODELS[args.model]['label'],
        'checkpoint': checkpoint,
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'amp': args.amp,
        'optimizer': OPTIMIZER,
        'lr0': LR0,
        'mosaic': MOSAIC,
        'mixup': MIXUP,
        'seed': SEED,
        'train_seconds': train_seconds,
        'resumed': resumed,
        'weights': best_path,
    }

    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f'Training completed in {train_seconds / 3600:.2f} h')
    print(f'Best weights: {best_path}')


if __name__ == '__main__':
    main()
