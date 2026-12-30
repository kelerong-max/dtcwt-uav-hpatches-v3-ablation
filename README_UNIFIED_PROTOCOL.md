# Unified HPatches full-image benchmark

This project evaluates DTCWT, SIFT, ORB, SuperPoint and R2D2 with one full-image
HPatches protocol. It reports repeatability, matching score and MMA at 1, 3, 5
and 10 pixels. All methods use the same original image coordinates, the same
top-k limit and the same coordinate-space NMS radius.

The official HPatches benchmark repository defines the patch-level tasks and
strict evaluation protocol at <https://github.com/hpatches/hpatches-benchmark>.
This project uses the corresponding full-sequence homography evaluation used
by modern detector/descriptor papers, including R2D2. The definitions are
written in `metrics.py` and recorded in every `summary.json`.

## Install

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For SuperPoint, install the official LightGlue package:

```bash
pip install git+https://github.com/cvg/LightGlue.git
```

For R2D2, clone the official repository and download one of its checkpoints.
The official R2D2 implementation is released under CC BY-NC-SA 3.0, so check
its license before using it outside non-commercial research.

```bash
git clone https://github.com/naver/r2d2.git ../r2d2
# place r2d2_WASF_N16.pt under ../r2d2/models/
```

## Unified evaluation

The recommended setting is 1000 points per image and a 4-pixel NMS radius.
All selected methods are evaluated using the same settings.

```bash
python run_benchmark.py \
  --data /path/to/HPatches \
  --methods dtcwt,sift,orb \
  --dtcwt-ckpt /path/to/dtcwt_hpatches_v24.pt \
  --topk 1000 --nms 4 --out results_official
```

Add SuperPoint and R2D2 after installing their backends:

```bash
python run_benchmark.py \
  --data /path/to/HPatches \
  --methods all \
  --dtcwt-ckpt /path/to/dtcwt_hpatches_v24.pt \
  --r2d2-root ../r2d2 \
  --r2d2-model ../r2d2/models/r2d2_WASF_N16.pt \
  --device cuda --topk 1000 --nms 4 --out results_all
```

If an optional backend is not installed, the run continues and records its
status as `unavailable` in `summary.json`.

## Metrics

- `repeatability` is the number of mutual detected-point correspondences
  within 3 pixels divided by the smaller number of detections in the shared
  viewpoint region.
- `matching_score` is the number of mutual descriptor matches that are correct
  within 3 pixels divided by the smaller number of visible detections.
- `mma@1`, `mma@3`, `mma@5`, and `mma@10` are the fractions of mutual descriptor
  matches whose homography transfer error is below each threshold.

The CSV files contain per-pair values and separate illumination (`i_`) and
viewpoint (`v_`) aggregate values are stored in `summary.json`.

## Important comparison rule

Do not compare the old V2.4 `matching_accuracy` directly with this benchmark.
The old evaluator used raw top-k points and a custom mutual-match ratio. This
project fixes the image coordinate system, NMS radius, top-k and metric names
so that all five methods share one protocol.
