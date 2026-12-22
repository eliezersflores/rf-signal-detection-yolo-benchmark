'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Single-image inference latency of every configuration, measured in one
session.

eval_yolo.py measures latency at the end of each evaluation, so the figures of
different models come from different processes, run hours apart. Differences
of a few tenths of a millisecond between such figures can reflect the state of
the GPU rather than the models. The two inference modes of YOLOv26 differ by
much less than that, so they can only be compared on measurements taken
together. This script loads every configuration once and measures them in
interleaved rounds, each round running every configuration in turn with the
procedure of eval_yolo.py (warm-up runs, then timed runs on an image already in
memory, at batch size one). The reported figure is the median over all timed
runs of all rounds.

Usage:
    python measure_latency.py

Results are written to results/test/latency.json.
'''

import json
import os
import time

import numpy as np

import eval_yolo as ey
import paths
from models import CONFIG_ORDER, end2end_of, model_of

ROUNDS = 3
IMGSZ = 640


def main():
    import cv2
    from ultralytics import YOLO

    image_path = sorted(
        os.path.join(paths.images_dir('test'), f)
        for f in os.listdir(paths.images_dir('test'))
        if f.lower().endswith('.png')
    )[0]
    image = cv2.imread(image_path)

    models = {
        c: YOLO(os.path.join(paths.RUNS_DIR, 'train', model_of(c),
                             'weights', 'best.pt'))
        for c in CONFIG_ORDER
    }

    def run(config):
        return models[config].predict(
            source=image, imgsz=IMGSZ, conf=ey.CONF, iou=ey.IOU_NMS,
            save=False, verbose=False, end2end=end2end_of(config),
        )

    samples = {c: [] for c in CONFIG_ORDER}

    for r in range(ROUNDS):
        for c in CONFIG_ORDER:
            for _ in range(ey.LATENCY_WARMUP):
                run(c)
            for _ in range(ey.LATENCY_RUNS):
                t0 = time.perf_counter()
                run(c)
                samples[c].append((time.perf_counter() - t0) * 1000.0)
        print(f'round {r + 1}/{ROUNDS}: '
              + ', '.join(f'{c} {np.median(samples[c][-ey.LATENCY_RUNS:]):.2f}'
                          for c in CONFIG_ORDER), flush=True)

    out = {
        'image': os.path.basename(image_path),
        'rounds': ROUNDS,
        'warmup_runs': ey.LATENCY_WARMUP,
        'timed_runs_per_round': ey.LATENCY_RUNS,
        'latency_ms': {c: float(np.median(v)) for c, v in samples.items()},
        'latency_p95_ms': {c: float(np.percentile(v, 95))
                           for c, v in samples.items()},
        'round_medians_ms': {
            c: [float(np.median(v[i * ey.LATENCY_RUNS:(i + 1) * ey.LATENCY_RUNS]))
                for i in range(ROUNDS)]
            for c, v in samples.items()
        },
    }

    path = os.path.join(paths.RESULTS_DIR, 'test', 'latency.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    for c in CONFIG_ORDER:
        print(f'{c:<14} {out["latency_ms"][c]:6.2f} ms '
              f'(rounds {out["round_medians_ms"][c]})')
    print(f'Written to {path}')


if __name__ == '__main__':
    main()
