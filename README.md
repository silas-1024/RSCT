# RSCT

Core PyTorch implementation for single-object tracking in satellite video.
This release includes the model, inference code and three dataset presets.
Training pipelines, datasets and trained weights are outside this release.

## How it works

1. [Camera motion](lib/utils/global_motion.py) is estimated between consecutive frames with ORB and RANSAC. Each previous box is transformed into the next frame.
2. The [motion module](lib/models/seqtrack/motion_module.py) encodes the difference between observed and transformed boxes. A reliability estimator weights the residuals before temporal encoding.
3. The [decoder](lib/models/seqtrack/decoder.py) applies a channel-wise sigmoid gate to the values in cross-attention.
4. The [tracker](lib/test/tracker/seqtrack.py) uses a Kalman-style residual state update (KRSU) to refine the predicted center during inference.

## Setup

Run commands from the repository root. The tested environment uses Python 3.8,
PyTorch 1.11.0, torchvision 0.12.0 and CUDA 11.3. Full tracking requires a CUDA GPU.

```bash
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The CPU tests need no checkpoint or dataset. They check perfect compensation,
identity transforms and missing motion inputs.

## Track one sequence

Use a trusted, compatible PyTorch checkpoint containing the model state under
`net` (export with `torch.save({"net": model.state_dict()}, "rsct.pt")`).
The checkpoint must include the visual backbone. Generic ViT weights alone
cannot run the tracker.

| Preset | Cache dataset name | History (frames) |
| --- | --- | ---: |
| viso | viso | 7 |
| sv248s | sv248s_test | 7 |
| satsot | satsot | 5 |

Place zero-padded RGB frames in `data/demo/img/` in chronological order,
for example `000001.jpg`, `000002.jpg`. Use unique sequence directory names.
Generate a fresh cache for each dataset. This script uses images only.
Earlier preprocessing code could mask annotated objects during registration.
Caches generated with such masks can change predictions and should be excluded
from evaluation.

```bash
python tools/precompute_affine_cache.py --dataset-root data/demo \
  --dataset-name viso --cache-root residual_data/affine_cache --workers 1 --overwrite

python track.py --dataset viso --sequence demo --frames data/demo/img \
  --checkpoint rsct.pt --box 120 130 22 28 --output predictions.csv
```

Replace the example box with the first-frame annotation in pixel coordinates
`x y width height`, measured from the top left. The CSV contains one box per
frame in the same format, including the initial box. Missing or rejected
transforms fall back to identity. Check the precomputation summary for fallback
rates and match the sequence name to the cache filename.

## Acknowledgments

The tracker builds on [SeqTrackv2](https://github.com/chenxin-dlut/SeqTrackv2).
Its [MIT license](LICENSE.SeqTrackv2) applies to the upstream code.
The ViT implementation also credits [timm](https://github.com/huggingface/pytorch-image-models).
