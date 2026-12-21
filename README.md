# RSCT

**Single-object tracking in satellite videos**

[Highlights](#highlights) · [Installation](#installation) · [Configurations](#configurations) · [Data preparation](#data-preparation) · [Run RSCT](#run-rsct)

This repository provides the official PyTorch implementation of RSCT. Given a bounding box in the first frame, RSCT tracks the target by combining visual predictions with its motion history after compensating for camera motion.

## News

- **2026-12-21** — Released the core model, single-sequence inference code and configurations for VISO, SV248S and SatSOT.

**Release scope.** Training code and trained checkpoints are not included. You can run the CPU tests and prepare the affine cache without weights. Tracking requires a compatible RSCT checkpoint and a CUDA GPU.

## Highlights

- **Residual motion encoding.** Camera motion can shift the entire scene. RSCT [warps the previous box](lib/utils/global_motion.py) into the current frame, then [weights and encodes](lib/models/rsct/motion_module.py) the remaining changes in position and size.
- **Motion-guided decoding.** The [decoder](lib/models/rsct/decoder.py) converts the motion features into a channel-wise gate that modulates the visual values in cross-attention.
- **Kalman-style residual state update (KRSU).** At inference time, the [tracker](lib/test/tracker/rsct.py) combines a motion prior with the visual observation to refine the target center.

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

| Dataset | Configuration | History | Preprocessing `--dataset-name` | Tracking `--dataset` |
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

## Run RSCT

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

## Contact

For questions about the implementation, please [open an issue](https://github.com/silas-1024/RSCT/issues) with your configuration, command and environment details.

## License

See the [third-party license](LICENSE.third-party) for inherited code.
