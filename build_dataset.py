'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Builds the YOLO-format spectrogram dataset of the benchmark from the CSRD2025
STFT tensors and COCO annotations.

Inputs are the outputs of the CSRD2025 pipeline of the companion fork
(https://github.com/eliezersflores/ChangShuoRadioData):

    <data-root>/CSRD2025/stft/<window>/*.mat               stftTensor, 513 x M x 2
    <data-root>/CSRD2025/coco_annotations_<window>_<split>.json

Each tensor holds the real and imaginary parts of the STFT over the 513
non-negative frequency bins (rows) and the M time frames (columns). The image
is the power spectrogram in dB,

    img = 10*log10(max(|STFT|^2, eps_floor)),

the only representation that a monitoring receiver, which records no phase,
can also supply. It is then min-max normalized to 8 bits per image and resized
to 640 x 640 with MATLAB's antialiased bicubic interpolation (see
matlab_imresize.py), and every annotation becomes a single-class YOLO box.

Usage:
    python build_dataset.py --data-root <dir holding CSRD2025/>
    python build_dataset.py --data-root <dir> --out <dir>   # then set
                                                           # RF_YOLO_DATASET
'''

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
from PIL import Image

import paths
from matlab_imresize import imresize, round_half_up

# Default: the data/ folder of a ChangShuoRadioData checkout placed next to
# this repository. The STFT tensors take 163 GB for the Hamming window.
DEFAULT_DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 '..', 'ChangShuoRadioData', 'data')

TARGET = 640

# Floor of the dB conversion, relative to the peak power of each image. 1e-12
# in power is a dynamic range of 120 dB: wide enough that no physical emission
# is clipped, narrow enough that a numerically empty bin cannot map to -Inf
# and collapse the contrast of the min-max step.
EPS_FLOOR_REL = 1e-12


def to_uint8_minmax(img):
    '''Per-image min-max to [0,255], with MATLAB's rounding cast.'''
    lo = img.min()
    hi = img.max()

    if hi > lo:
        norm = (img - lo) / (hi - lo)
    else:
        norm = np.zeros_like(img)

    return np.clip(round_half_up(255.0 * norm), 0, 255).astype(np.uint8)


def power_db(re, im, eps_floor_rel=EPS_FLOOR_REL):
    '''Power spectrogram in dB, floored relative to the per-image peak.'''
    p = re.astype(np.float64) ** 2 + im.astype(np.float64) ** 2
    peak = p.max()

    if peak <= 0:
        # Numerically empty frame; min-max is undefined anyway.
        return np.zeros_like(p)

    return 10.0 * np.log10(np.maximum(p, peak * eps_floor_rel))


def render(mat_path):
    '''Returns the 640x640 uint8 image and the original (height, width).

    Rows of stftTensor are frequency (non-negative frequencies only) and
    columns are time. The number of frequency bins is fixed at 513, but the
    time axis length varies per frame, from 513 to 14,109 columns across the
    dataset, so every image is squashed to a square by a different factor.
    '''
    t = sio.loadmat(mat_path)['stftTensor']

    img = power_db(t[:, :, 0], t[:, :, 1])

    return imresize(to_uint8_minmax(img), (TARGET, TARGET)), img.shape


def yolo_lines(anns, orig_h, orig_w):
    '''COCO boxes to YOLO lines, as in convert_coco_yolo.m of the fork.'''
    scale_x = TARGET / orig_w
    scale_y = TARGET / orig_h

    lines = []

    for ann in anns:
        bx, by, bw, bh = ann['bbox']

        x = bx * scale_x
        y = by * scale_y
        w = bw * scale_x
        h = bh * scale_y

        # One-pixel minimum box size, as in convert_coco_yolo.m of the fork.
        w = max(w, 1.0)
        h = max(h, 1.0)

        xc = min(max((x + w / 2.0) / TARGET, 0.0), 1.0)
        yc = min(max((y + h / 2.0) / TARGET, 0.0), 1.0)
        wn = min(max(w / TARGET, 0.0), 1.0)
        hn = min(max(h / TARGET, 0.0), 1.0)

        # granularity 'binary': every category collapses to class 0.
        lines.append(f'0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}')

    return lines


def load_split(data_root, window, split):
    path = os.path.join(data_root, 'CSRD2025',
                        f'coco_annotations_{window}_{split}.json')

    with open(path, 'r', encoding='utf-8') as f:
        coco = json.load(f)

    by_image = {}
    for ann in coco['annotations']:
        by_image.setdefault(ann['image_id'], []).append(ann)

    return [(im['file_name'], by_image.get(im['id'], []),
             im['height'], im['width'])
            for im in coco['images']]


_CTX = {}


def _init(ctx):
    _CTX.update(ctx)


def _one(item):
    file_name, anns, coco_h, coco_w = item
    base = os.path.splitext(file_name)[0]

    mat_path = os.path.join(_CTX['mat_dir'], file_name)

    if not os.path.isfile(mat_path):
        return ('missing', base)

    if _CTX['labels_only']:
        # Box geometry depends on the original grid, which the annotation
        # file records, so the tensor payload need not be decoded.
        orig_h, orig_w = coco_h, coco_w
    else:
        img, (orig_h, orig_w) = render(mat_path)

        if (orig_h, orig_w) != (coco_h, coco_w):
            return ('shape_mismatch',
                    f'{base}: mat={orig_h}x{orig_w} coco={coco_h}x{coco_w}')

        Image.fromarray(img, mode='L').save(
            os.path.join(_CTX['out_images'], base + '.png'))

    with open(os.path.join(_CTX['out_labels'], base + '.txt'), 'w',
              encoding='utf-8') as f:
        for line in yolo_lines(anns, orig_h, orig_w):
            f.write(line + '\n')

    return ('ok', base)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=paths.DEFAULT_DATASET_ROOT)
    ap.add_argument('--data-root', default=DEFAULT_DATA_ROOT)
    ap.add_argument('--window', default='hamming',
                    choices=['hamming', 'hann', 'blackman'])
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--workers', type=int,
                    default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--labels-only', action='store_true')
    args = ap.parse_args()

    mat_dir = os.path.join(args.data_root, 'CSRD2025', 'stft', args.window)

    if not args.labels_only and not os.path.isdir(mat_dir):
        raise FileNotFoundError(
            f'STFT tensors not found: {mat_dir}. Pass --data-root pointing at '
            'the directory that holds CSRD2025/stft/.'
        )

    failures = 0

    for split in args.splits:
        items = load_split(args.data_root, args.window, split)

        if args.limit:
            items = items[:args.limit]

        out_images = os.path.join(args.out, 'images', split)
        out_labels = os.path.join(args.out, 'labels', split)
        os.makedirs(out_images, exist_ok=True)
        os.makedirs(out_labels, exist_ok=True)

        print(f'[{split}] {len(items)} images -> {out_images}', flush=True)

        done = 0
        missing = []
        mismatch = []

        ctx = dict(out_images=out_images,
                   out_labels=out_labels, labels_only=args.labels_only,
                   mat_dir=mat_dir)

        with Pool(args.workers, initializer=_init, initargs=(ctx,)) as pool:
            for status, base in pool.imap_unordered(_one, items, chunksize=8):
                if status == 'missing':
                    missing.append(base)
                elif status == 'shape_mismatch':
                    mismatch.append(base)

                done += 1

                if done % 500 == 0 or done == len(items):
                    print(f'  {done}/{len(items)}', flush=True)

        if missing:
            failures += len(missing)
            print(f'  [warn] {len(missing)} missing .mat, e.g. {missing[:3]}')

        if mismatch:
            failures += len(mismatch)
            print(f'  [error] {len(mismatch)} mat/coco shape mismatches, '
                  f'e.g. {mismatch[:3]}')

    print('done' if not failures else f'done with {failures} problems')


if __name__ == '__main__':
    main()
