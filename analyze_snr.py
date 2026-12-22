'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Per-annotation detection outcome of YOLOv26m on the test subset, joined with
the per-emission SNR stored in the CSRD2025 COCO annotations, and with the
box geometry. Reports P_D by SNR quartile, the SNR of missed against detected
emissions in the medium-area bin, and recall by aspect ratio inside that bin.

Image columns are time and rows are frequency, so the aspect ratio w/h is
duration over bandwidth: a low w/h is a short, wideband burst and a high w/h a
long, narrowband emission.

Usage:
    python analyze_snr.py --coco <data-root>/CSRD2025/coco_annotations_hamming_test.json
'''
import argparse, json, os
import numpy as np
import eval_yolo as ey
import paths

# Default: the test annotations of a ChangShuoRadioData checkout placed next
# to this repository, as for build_dataset.py.
DEFAULT_COCO = os.path.join(os.path.dirname(paths.REPO_DIR), 'ChangShuoRadioData',
                            'data', 'CSRD2025', 'coco_annotations_hamming_test.json')

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--coco', default=DEFAULT_COCO)
    args = ap.parse_args()

    from ultralytics import YOLO
    gt = ey.read_ground_truth('test', 640)
    model = YOLO(os.path.join(paths.RUNS_DIR, 'train', 'yolo26m', 'weights', 'best.pt'))
    preds, _ = ey.collect_predictions(model, 'test', 640, 0.25, ey.IOU_NMS)

    coco = json.load(open(args.coco))
    imgs = {im['id']: im for im in coco['images']}
    snr_by_stem = {}
    for a in coco['annotations']:
        im = imgs[a['image_id']]
        stem = os.path.splitext(im['file_name'])[0]
        x, y, w, h = a['bbox']
        sx, sy = 640.0/im['width'], 640.0/im['height']
        snr_by_stem.setdefault(stem, []).append(
            ([x*sx, y*sy, (x+w)*sx, (y+h)*sy], a['snr']))

    rows = []  # (snr, area, w, h, detected)
    for stem, boxes in gt.items():
        pb, pc = preds.get(stem, (np.zeros((0, 4)), np.zeros(0)))
        order = np.argsort(-pc)
        taken = [False]*len(boxes)
        det = [False]*len(boxes)
        for box in pb[order]:
            best, bi = 0.0, -1
            for j, g in enumerate(boxes):
                if taken[j]: continue
                v = iou(box, g)
                if v > best: best, bi = v, j
            if best >= ey.IOU_MATCH and bi >= 0:
                taken[bi] = True; det[bi] = True
        cands = snr_by_stem.get(stem, [])
        for j, g in enumerate(boxes):
            best, bs = 0.0, None
            for cb, s in cands:
                v = iou(cb, g)
                if v > best: best, bs = v, s
            if best < 0.5: continue
            w, h = g[2]-g[0], g[3]-g[1]
            rows.append((bs, w*h, w, h, det[j]))

    r = np.array(rows, dtype=float)
    print(f'annotations matched to COCO: {len(r)} (ground truth: {sum(len(b) for b in gt.values())})')
    snr, area, w, h, det = r.T
    qs = np.quantile(snr, [0.25, 0.5, 0.75])
    print('SNR quartiles (dB):', np.round(qs,1), '| range:', round(snr.min(),1), '-', round(snr.max(),1))
    lo = -np.inf
    for i, hi in enumerate(list(qs)+[np.inf]):
        m = (snr > lo) & (snr <= hi)
        print(f'Q{i+1}: P_D = {100*det[m].mean():.1f}%  (n={m.sum()})')
        lo = hi
    med = (area >= 32*32) & (area < 96*96)
    print(f'medium bin: mean SNR of detected {snr[med & (det>0)].mean():.1f} dB, '
          f'of missed {snr[med & (det==0)].mean():.1f} dB')
    ar = w/h
    t = np.quantile(ar[med], [1/3, 2/3])
    labels = ['short-wideband', 'intermediate', 'long-narrowband']
    lo = -np.inf
    for i, hi in enumerate(list(t)+[np.inf]):
        m = med & (ar > lo) & (ar <= hi)
        print(f'medium bin, {labels[i]} (w/h<={np.round(hi,2)}): '
              f'P_D = {100*det[m].mean():.1f}% (n={m.sum()}, mean SNR {snr[m].mean():.1f} dB)')
        lo = hi

if __name__ == '__main__':
    main()
