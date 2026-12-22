## Source code associated with the paper

# **Radio Signal Detection in Spectrograms Using YOLOv26: A Comparative Study of Model Size and Architectural Generation**

*Extended version of the SBrT 2026 paper "Fine-Tuned YOLOv26 for Automated Detection of Radio Signals in Spectrograms", submitted to the Journal of Communication and Information Systems (JCIS).*

Developed mainly by **Prof. Eliezer Soares Flores** (https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao).

If you are interested in this work, would like to discuss possible collaborations, or encounter any difficulties reproducing the experiments, please feel free to contact me at:

**eliezersflores@gmail.com**

## 1. What this repository adds to the conference version

The conference version fine-tuned a single detector, YOLOv26m, and reported one
operating point. This repository keeps the task, the simulated frames and the
training recipe, builds the spectrograms as power in dB (the representation
that a monitoring receiver, which records no phase, can also supply), and
extends the evaluation along four directions:

1. **A scale study.** All five YOLOv26 variants (nano, small, medium, large,
   extra large) are fine-tuned with an identical recipe, which answers how much
   detection performance is actually bought by model capacity on this task.
   The conference paper adopted the medium variant on the basis of its
   reputation for balancing accuracy and cost, without measuring the
   alternatives.

2. **A generation study.** The medium variant of four YOLO generations
   (YOLOv26m, YOLOv12m, YOLO11m, YOLOv8m) is compared at a fixed scale, which
   separates the contribution of the architecture generation from the
   contribution of capacity.

3. **A fully specified evaluation protocol.** Detection performance is reported
   from an explicit, reproducible greedy matching of predictions to
   annotations at stated confidence and IoU thresholds, together with a sweep
   over the confidence threshold and a stratification of the probability of
   detection by the time-frequency area, shape and SNR of each emission. The
   detectors are compared at a matched precision of 90%, with the confidence
   threshold chosen on the validation subset, and every comparison is assessed
   by a paired bootstrap over simulated frames. The conference version relied
   on the confusion matrix plotted internally by the framework, whose operating
   point was never stated.

4. **Both inference modes of YOLOv26.** YOLOv26 is trained with two heads and
   runs by default end to end, without non-maximum suppression (NMS). The same
   weights can also run the one-to-many head followed by NMS (Ultralytics
   option `end2end=False`). Both modes are evaluated, which gives 13
   configurations from 8 trained detectors: `yolo26n` to `yolo26x` (default
   mode), `yolo26n_nms` to `yolo26x_nms` (NMS mode), `yolo12m`, `yolo11m` and
   `yolov8m`.

The task is unchanged: **single-class detection**, in which every annotated
emission is an instance of `signal` regardless of its modulation format. The
objective is to localize the time-frequency occupancy of radio emissions, not
to classify them.

## 2. Environment setup

```bash
conda env create -f environment.yml
conda activate yolo26
```

The experiments reported in the paper were run with Ultralytics 8.4.102 and
PyTorch 2.10 (CUDA 12.8) on an NVIDIA RTX 4090.

## 3. Dataset

The experiments are based on **CSRD2025**
(https://github.com/Singingkettle/ChangShuoRadioData), a large-scale benchmark
of synthetically generated radio-frequency signals provided as raw complex
baseband IQ samples, with annotations describing the temporal and spectral
occupancy of each signal component.

The simulation and the STFT stage run in the CSRD2025 pipeline of the
companion fork (https://github.com/eliezersflores/ChangShuoRadioData), which
simulates a reduced subset of 10,000 frames, computes the STFT of every
receiver output with a Hamming window (L = 256, H = 240, K = 1024, 513
non-negative frequency bins) and writes COCO annotations:

```text
<data-root>/CSRD2025/
├── stft/hamming/*.mat                          stftTensor: 513 x M x 2 (Re, Im)
└── coco_annotations_hamming_{train,val,test}.json
```

`build_dataset.py` turns those tensors into the detector inputs: power in dB,
`10 log10(max(|STFT|^2, 1e-12 max|STFT|^2))`, min-max normalized to 8 bits per
image and resized to 640 x 640 with MATLAB's antialiased bicubic
interpolation (`matlab_imresize.py`), and every annotation becomes a
single-class YOLO box. Rows are frequency and columns are time.

```bash
python build_dataset.py --data-root /path/to/ChangShuoRadioData/data
```

The dataset is written to `data/csrd2025_powerdb/` (or wherever `--out`
points, in which case set `RF_YOLO_DATASET` to that directory). It holds
17,194 images, partitioned 80/10/10 into training, validation and test
subsets:

| Split | Images | Annotated boxes |
| --- | --- | --- |
| train | 13,736 | 75,363 |
| val | 1,747 | 9,509 |
| test | 1,711 | 9,451 |

The test subset comes from 695 simulated frames, each observed by up to four
receivers; the bootstrap resamples frames, not images, for that reason.
Verify where the dataset is found with:

```bash
python paths.py
```

The Ultralytics dataset YAML (`config/`) is **generated** rather than
committed, because it embeds an absolute path.

## 4. Training recipe

The recipe is the one of the conference paper and is held fixed for every
model of the benchmark:

| Setting | Value |
| --- | --- |
| Epochs | 100 |
| Batch size | 16 |
| Image size | 640 |
| Optimizer | AdamW, `lr0 = 0.001` |
| Mixed precision | disabled |
| Mosaic / mixup | 1.0 / 0.1 |
| Seed | 0, deterministic |

Holding the recipe fixed is what makes the comparison across scales and
generations interpretable; tuning each model separately would confound the
architecture with the hyperparameter search budget. Mixed precision is left
disabled to match the conference setup, at a substantial cost in wall-clock
time; `--amp` enables it for anyone who prefers the faster path.

## 5. Execution order

1. Download the COCO-pretrained checkpoints and build the dataset (Section 3):

```bash
bash weights/fetch_weights.sh
python build_dataset.py --data-root /path/to/ChangShuoRadioData/data
```

2. Fine-tune and evaluate every model, sequentially and each in its own
subprocess, and evaluate the NMS mode of each YOLOv26 model from the same
weights. Sequential execution is required rather than merely convenient: the
models are compared on measured latency, and concurrent GPU jobs would
contaminate those measurements.

```bash
python run_benchmark.py
```

Individual configurations can be run directly:

```bash
python train_yolo.py --model yolo26m
python eval_yolo.py  --model yolo26m     --split test
python eval_yolo.py  --model yolo26m_nms --split test   # same weights, NMS mode
```

3. Derive every remaining result, table and figure of the paper (threshold
selection on validation, failure modes, SNR and shape strata, paired bootstrap,
single-session latency, framework confusion-matrix probe, qualitative figure):

```bash
python finalize.py --coco /path/to/ChangShuoRadioData/data/CSRD2025/coco_annotations_hamming_test.json
```

The result files of the paper are committed under `results/`, so the tables
and figures can be regenerated without any GPU work:

```bash
python make_tables.py
```

## 6. Evaluation protocol

`eval_yolo.py` produces three groups of results.

**Standard detection metrics** — mAP@0.5, mAP@0.5:0.95, precision and recall,
as computed by the Ultralytics validator, which place the results in the usual
object-detection frame of reference.

**Box-level confusion counts** — true positives, false positives and false
negatives obtained by greedy, confidence-ordered matching of predictions to
annotations at a stated confidence threshold (0.25 by default) and IoU
threshold (0.5 by default). Each annotation absorbs at most one prediction and
each prediction matches at most one annotation, so duplicated detections of
the same emission count as false positives. From these counts the probability
of detection `P_D` and the precision are reported, in the same form as the
conference paper but with the operating point made explicit. A sweep over the
confidence threshold is also stored.

**Area-stratified detection** — `P_D` within the small, medium and large area
bins of the COCO convention, computed on absolute pixel areas of the
640 x 640 images.

The remaining scripts build on these results:

- **Matched precision** (`select_threshold.py`). For every configuration, the
  lowest confidence threshold on a grid from 0.01 to 0.90 at which precision
  on the validation subset reaches 90% (95% and 98% for robustness); `P_D` is
  then measured on the test subset at that threshold.
- **Paired bootstrap** (`paired_bootstrap.py`). Differences between
  configurations in AP, `P_D` at 0.25 and `P_D` at matched precision, with
  95% intervals from 1000 resamples of the 695 test frames, so that the
  receivers of one frame stay together. It also stores the statistics of the
  emissions less than 8 pixels tall.
- **Latency** (`measure_latency.py`). All 13 configurations in one session,
  3 interleaved rounds of 20 warm-up and 100 timed single-image inferences
  each; the median of the 300 timed runs is reported.

Note on the false-alarm probability: `P_F` in the classical
detection-theoretic sense is not reported, and cannot be, because the
object-detection protocol adopted here does not define an explicit negative
hypothesis space, such as a fixed set of non-target trials or background
cells, from which it could be estimated. False positives are counted, but a
count of false positives is not a probability of false alarm.

## 7. Outputs

Committed (the results of the paper):

```text
results/
├── test/<config>/metrics.json      per-configuration evaluation (13 configurations)
├── test/paired_bootstrap.json      matched precision, paired differences, thin emissions
├── test/latency.json               single-session latency
├── test/failure_modes.json         failure modes of the missed annotations
├── test/snr_and_aspect.txt         detection by SNR and by box shape
├── threshold_selection.json        validation thresholds and confidence sweeps
├── protocol_probe.json             framework confusion matrix vs. explicit matching
├── qualitative/                    images of the qualitative figure
└── tables/                         paper_table_*.tex, figures, summary.csv
```

Not committed (regenerated by the scripts):

```text
data/csrd2025_powerdb/              spectrogram dataset (build_dataset.py)
runs/train/<model>/                 Ultralytics training run, weights/best.pt
runs/eval/                          validation plots and cached predictions
results/logs/                       per-run stdout/stderr
weights/*.pt                        pretrained checkpoints (fetch_weights.sh)
config/                             generated dataset YAML
```

## 8. Files

| File | Purpose |
| --- | --- |
| `build_dataset.py` | Power-dB spectrogram dataset from the CSRD2025 STFT tensors |
| `matlab_imresize.py` | MATLAB-equivalent antialiased bicubic resize |
| `paths.py` | Dataset resolution, YAML generation, label-cache clearing |
| `models.py` | Registry of the detectors, the two comparison axes and the 13 configurations |
| `train_yolo.py` | Fine-tunes one detector (resumes an interrupted run) |
| `eval_yolo.py` | Evaluation: standard metrics, box-level matching, area strata, latency |
| `run_benchmark.py` | Driver over the whole training and evaluation queue |
| `select_threshold.py` | Confidence thresholds at matched precision, chosen on validation |
| `analyze_failures.py` | Failure modes of the missed annotations |
| `analyze_snr.py` | Detection by SNR quartile and by box shape |
| `paired_bootstrap.py` | Frame-clustered paired bootstrap of every comparison |
| `measure_latency.py` | Single-session latency of all configurations |
| `make_qualitative.py` | Images of the qualitative figure |
| `make_tables.py` | Tables and figures of the paper |
| `finalize.py` | Runs every post-processing step in order |
| `weights/fetch_weights.sh` | Downloads and size-verifies the pretrained checkpoints |
