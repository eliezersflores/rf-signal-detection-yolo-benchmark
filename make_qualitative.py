'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Renders test spectrograms with the predictions of one detector (yellow) and
the annotations (purple), for the qualitative figure of the paper.

The power-in-dB image is shown with a pseudo-color map whose black level
adapts to each image: the darkest BLACK_PERCENTILE of the pixels are drawn
black and the rest run from blue to green. Predictions are drawn at the
operating point of the paper, confidence 0.25. Images are stored with a
64-color palette, which is visually lossless here and keeps the paper within
the size limit of the journal.

Usage:
    python make_qualitative.py --stems Frame_009065_Rx_0004 Frame_009425_Rx_0002
    python make_qualitative.py --suggest      # lists candidate images
'''

import argparse
import os
import re

import cv2
import numpy as np

import eval_yolo as ey
import paths

MODEL = 'yolo26m'
CONF = ey.CONF
BLACK_PERCENTILE = 0.80
SIGNAL_GAMMA = 0.55
PRED_COLOR = (0, 255, 255)   # yellow, BGR
GT_COLOR = (128, 0, 128)     # purple, BGR
OUT_DIR = os.path.join(paths.RESULTS_DIR, 'qualitative')


def colormap(gray):
    '''Adaptive black-blue-cyan-green map of an 8-bit image.'''
    cdf = np.cumsum(np.bincount(gray.ravel(), minlength=256))
    thr = int(np.clip(np.searchsorted(cdf, BLACK_PERCENTILE * cdf[-1]), 1, 254)) / 255.0
    lut = np.zeros((256, 1, 3), dtype=np.uint8)

    for i in range(256):
        t = i / 255.0
        if t <= thr:
            continue
        u = np.clip((t - thr) / (1.0 - thr), 0.0, 1.0) ** SIGNAL_GAMMA
        if u < 0.25:
            a = u / 0.25
            bgr = (30 + 150 * a, 40 * a, 0)
        elif u < 0.60:
            a = (u - 0.25) / 0.35
            bgr = (180 + 75 * a, 40 + 140 * a, 0)
        else:
            a = (u - 0.60) / 0.40
            bgr = (255 - 155 * a, 180 + 75 * a, 60 * a)
        lut[i, 0] = [int(v) for v in bgr]

    return cv2.LUT(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), lut)


def predictions():
    path = os.path.join(paths.RUNS_DIR, 'eval', 'cached_predictions',
                        f'{MODEL}_test.npz')
    return np.load(path, allow_pickle=True)['predictions'].item()


def outcome(boxes, conf, gt):
    '''Greedy confidence-ordered matching of eval_yolo; returns TP, FP, FN.'''
    keep = conf >= CONF
    boxes, conf = boxes[keep][np.argsort(-conf[keep])], conf[keep]
    ious = ey.iou_matrix(boxes, gt)
    taken = np.zeros(len(gt), dtype=bool)
    tp = 0
    for p in range(len(boxes)):
        cand = ious[p].copy() if len(gt) else np.zeros(0)
        cand[taken] = -1.0
        if len(cand) and cand.max() >= ey.IOU_MATCH:
            taken[int(cand.argmax())] = True
            tp += 1
    return tp, len(boxes) - tp, int((~taken).sum()), taken


def render(stem, preds, gt):
    gray = cv2.imread(os.path.join(paths.images_dir('test'), stem + '.png'),
                      cv2.IMREAD_GRAYSCALE)
    vis = colormap(gray)
    for x1, y1, x2, y2 in gt[stem].astype(int):
        cv2.rectangle(vis, (x1, y1), (x2, y2), GT_COLOR, 8)
    boxes, conf = preds[stem]
    for x1, y1, x2, y2 in boxes[conf >= CONF].astype(int):
        cv2.rectangle(vis, (x1, y1), (x2, y2), PRED_COLOR, 2)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f'{stem}_{MODEL}.png')
    from PIL import Image
    rgb = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    rgb.quantize(64, method=Image.Quantize.MEDIANCUT).save(out, optimize=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stems', nargs='*', default=[])
    parser.add_argument('--suggest', action='store_true')
    args = parser.parse_args()

    gt = ey.read_ground_truth('test', 640)
    preds = predictions()

    if args.suggest:
        for stem in gt:
            tp, fp, fn, taken = outcome(*preds[stem], gt[stem])
            h = gt[stem][:, 3] - gt[stem][:, 1]
            thin_missed = int(((h < 8) & ~taken).sum())
            print(f'{stem} n={len(gt[stem])} tp={tp} fp={fp} fn={fn} '
                  f'thin_missed={thin_missed}')

    for stem in args.stems:
        print(render(stem, preds, gt))


if __name__ == '__main__':
    main()
