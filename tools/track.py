"""Run RSCT on one directory of zero-padded video frames."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from lib.config.rsct.config import cfg, update_config_from_file
from lib.test.tracker.rsct import RSCT

DATASETS = {"viso": "viso", "sv248s": "sv248s_test", "satsot": "satsot"}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--box", type=float, nargs=4, required=True)
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()
    frames = sorted(p for p in args.frames.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})
    if not frames:
        parser.error("No frames found")
    update_config_from_file(PROJECT_ROOT / f"experiments/rsct/{args.dataset}.yaml")
    params = SimpleNamespace(
        cfg=cfg, checkpoint=args.checkpoint, debug=False,
        template_factor=cfg.TEST.TEMPLATE_FACTOR, template_size=cfg.TEST.TEMPLATE_SIZE,
        search_factor=cfg.TEST.SEARCH_FACTOR, search_size=cfg.TEST.SEARCH_SIZE,
    )
    tracker = RSCT(params, DATASETS[args.dataset])
    boxes = [args.box]
    for index, path in enumerate(frames):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if index == 0:
            tracker.initialize(image, {"init_bbox": args.box, "seq_name": args.sequence})
        else:
            boxes.append(tracker.track(image)["target_bbox"])
    np.savetxt(args.output, boxes, delimiter=",", fmt="%.6f")


if __name__ == "__main__":
    main()
