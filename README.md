<div align="center">

# Residual State-Conditioned Tracking: A Kalman-Style Closed-Loop Framework for Satellite Video Tracking

**Jiahao Wang**<sup>1</sup> · **Suran Li**<sup>1</sup> · **Shengzhao Guo**<sup>1</sup> · **Shuo Li**<sup>2</sup> · **Jingyu Wang**<sup>1,✉</sup>

<sup>1</sup> Northwestern Polytechnical University, Xi’an &nbsp; · &nbsp; <sup>2</sup> Northwest University, Xi’an<br>
<sup>✉</sup> Corresponding author

[Overview](#overview) · [Results](#results) · [Installation](#installation) · [Configurations](#configurations) · [Data preparation](#data-preparation) · [Training](#training) · [Testing](#testing) · [Evaluation](#evaluation) · [Demo](#single-sequence-demo) · [Citation](#citation)

</div>

## Overview

This repository provides the official PyTorch implementation of **Residual State-Conditioned Tracking (RSCT)** for satellite videos. When the camera moves, even a stationary object can appear to travel across the frame. RSCT compensates for camera motion before using the target’s trajectory to guide visual tracking.

![RSCT framework showing visual decoding, residual motion estimation, and the inference-time center update with closed-loop feedback](assets/rsct-framework.png)

*Figure 2 from the paper.* The residual motion state gates the decoder’s visual values. During inference, KRSU refines the box center while preserving the predicted width and height. The refined box becomes part of the history for the next frame.

## News

- **2026-12-21** — Released the core model, single-sequence inference code and configurations for VISO, SV248S and SatSOT.

**Release scope.** Training code and trained checkpoints are not included. You can run the CPU tests and prepare the affine cache without weights. Tracking requires a compatible RSCT checkpoint and a CUDA GPU.

## Highlights

- **Residual motion encoding.** Camera motion can shift the entire scene. RSCT [warps the previous box](lib/utils/global_motion.py) into the current frame, then [weights and encodes](lib/models/rsct/motion_module.py) the remaining changes in position and size.
- **Motion-guided decoding.** The [decoder](lib/models/rsct/decoder.py) converts the motion features into a channel-wise gate that modulates the visual values in cross-attention.
- **Kalman-style residual state update (KRSU).** At inference time, the [tracker](lib/test/tracker/rsct.py) combines a motion prior with the visual observation to refine the target center.

## Results

### Satellite video tracking

Tables 1 and 2 of the paper report the following scores on a 0–1 scale. Higher is better. RSCT runs at **over 50 FPS** on a single NVIDIA RTX 4090 in the paper’s setup.

| Benchmark | Success (SR) ↑ | Precision (PR) ↑ | ENUS ↑ |
| :--- | ---: | ---: | ---: |
| SV248S | **0.541** | **0.839** | **0.338** |
| SatSOT | **0.516** | **0.712** | — |
| VISO | **0.319** | **0.676** | — |

<details>
<summary><strong>Component ablations on SV248S</strong> · Paper, Table 3</summary>

Adding KRSU to residual state estimation improves success by **2.46 percentage points** and precision by **1.57 percentage points**.

| Variant | SR (%) ↑ | PR (%) ↑ |
| :--- | ---: | ---: |
| **Full RSCT** | **54.12** | **83.86** |
| Without KRSU | 51.66 | 82.29 |
| Raw displacement with value gating | 49.54 | 81.02 |
| Without value gating | 51.27 | 81.87 |
| Without reliability weighting | 50.57 | 81.69 |
| Fixed process and observation uncertainties | 53.01 | 83.14 |
| Fixed process uncertainty | 53.70 | 82.98 |
| Without coordinate confidence | 53.51 | 83.01 |
| Without closed-loop feedback | 52.04 | 82.28 |

</details>

<details>
<summary><strong>Robustness to affine registration failure on VISO</strong> · Supplement, Table 1</summary>

| Registration status | Sequences | Full RSCT SR / PR (%) | Without process uncertainty | Without closed-loop feedback |
| :--- | ---: | ---: | ---: | ---: |
| Valid throughout | 576 | **31.15 / 66.87** | 30.69 / 65.54 | 30.39 / 65.23 |
| Identity fallback throughout | 24 | **50.30 / 87.25** | 48.99 / 87.25 | 48.63 / 86.45 |

Each row represents a different set of sequences. Compare variants within a row to assess the effect of each component.

</details>

## Installation

We tested RSCT with Python 3.8, PyTorch 1.11.0, torchvision 0.12.0 and CUDA 11.3.

```bash
git clone https://github.com/silas-1024/RSCT.git
cd RSCT
conda create -n rsct python=3.8 -y
conda activate rsct
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
```

Run the [motion tests](tests/test_motion.py) from the repository root. All three tests should pass on CPU.

```bash
python -m unittest discover -s tests
```

## Configurations

Choose the same dataset for preprocessing and tracking. For SV248S, the two commands use different identifiers.

| Dataset | Configuration | History | Preprocessing `--dataset-name` | Demo `--dataset` |
| --- | --- | ---: | --- | --- |
| VISO | [viso.yaml](experiments/rsct/viso.yaml) | 7 frames | `viso` | `viso` |
| SV248S | [sv248s.yaml](experiments/rsct/sv248s.yaml) | 7 frames | `sv248s_test` | `sv248s` |
| SatSOT | [satsot.yaml](experiments/rsct/satsot.yaml) | 5 frames | `satsot` | `satsot` |

## Data preparation

The following example uses the VISO configuration and a sequence named `demo`. Give each sequence a unique directory name. Zero-pad frame numbers so sorting by filename preserves temporal order.

```text
RSCT/
├── data/
│   └── demo/
│       └── img/
│           ├── 000001.jpg
│           ├── 000002.jpg
│           └── ...
└── checkpoints/
    └── rsct.pt
```

### Estimate camera motion

Run the [preprocessing script](tools/precompute_affine_cache.py) once per sequence. It uses ORB features and RANSAC to estimate an affine transform between consecutive frames.

```bash
python tools/precompute_affine_cache.py \
    --dataset-root data/demo \
    --dataset-name viso \
    --cache-root residual_data/affine_cache \
    --workers 1 --overwrite
```

The script writes `residual_data/affine_cache/viso/demo.npz`. Check the reported fallback rate. The tracker uses an identity transform when an estimate is missing or rejected.

For evaluation, regenerate caches from images alone. Older caches computed with annotation masks may incorporate ground-truth information from later frames.

## Experiment workflow

> **Research code only.** The following command templates document the paper’s training, benchmark testing and evaluation workflow. The public release omits these three launchers and the trained weights. For single-sequence inference with a compatible checkpoint, see the [demo](#single-sequence-demo).

The examples use SV248S. Set `TRACKER` to the tracker registration name in the research checkout and `TRAIN_CONFIG` to its seven-frame training configuration. Use configuration names without the `.yaml` suffix.

### Training

Launch two distributed workers, one per GPU, from the research project root.

```bash
python -m torch.distributed.launch --nproc_per_node 2 lib/train/run_training.py \
    --script "$TRACKER" --config "$TRAIN_CONFIG" --save_dir .
```

The training run saves checkpoints under `checkpoints/train/<tracker>/<training-config>/`. The paper uses epoch 60. SV248S and VISO share the seven-frame checkpoint. SatSOT uses a separate five-frame checkpoint.

### Testing

Run each benchmark with two workers. The first positional argument selects the tracker, the second selects the inference configuration, and `--dataset_name` selects the split.

```bash
python tracking/test.py "$TRACKER" sv248s --dataset_name sv248s_test --threads 2
python tracking/test.py "$TRACKER" viso   --dataset_name viso        --threads 2
python tracking/test.py "$TRACKER" satsot --dataset_name satsot      --threads 2
```

### Evaluation

After testing, evaluate the saved predictions. Match the parameter name and dataset name to the corresponding test command.

```bash
python tracking/analysis_results.py \
    --tracker-name "$TRACKER" --parameter-name sv248s \
    --dataset-name sv248s_test --plot-types success,prec
```

The evaluator reports overlap AUC, overlap precision at 0.50 and 0.75, and center precision at 5 pixels. SV248S ENUS is evaluated separately.

## Single-sequence demo

Place a trusted checkpoint at `checkpoints/rsct.pt`. It must contain the full [RSCT model](lib/models/rsct/rsct.py) state dictionary, including the visual backbone, under the key `net`.

Replace `120 130 22 28` with the first-frame bounding box in pixels, in the order `x y width height`. The coordinates refer to the top-left corner of the box.

```bash
python tools/track.py \
    --dataset viso \
    --sequence demo \
    --frames data/demo/img \
    --checkpoint checkpoints/rsct.pt \
    --box 120 130 22 28 \
    --output predictions.csv
```

The [inference script](tools/track.py) writes one comma-separated box per frame, starting with the initial box. The output has no header. For another sequence, set `--sequence` to the cache filename without the `.npz` extension.

## Citation

If you use RSCT in your research, please cite our paper.

```bibtex
@inproceedings{wang2027rsct,
  title     = {Residual State-Conditioned Tracking: A {Kalman}-Style Closed-Loop Framework for Satellite Video Tracking},
  author    = {Wang, Jiahao and Li, Suran and Guo, Shengzhao and Li, Shuo and Wang, Jingyu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Contact

For questions about the implementation, please [open an issue](https://github.com/silas-1024/RSCT/issues) with your configuration, command and environment details.

## License

See the [third-party license](LICENSE.third-party) for inherited code.
