#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os, csv, random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Any, Iterable, Union
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import matplotlib.pyplot as plt

import torch
from transformers import Owlv2Processor, Owlv2ForObjectDetection

from utils.infer_utils import *
from utils.eval_utils import *
from utils.model_utils import *

# ========= Config =========
OUT_IDX    = Path("../index").resolve()                                   # where pos_<class>.pt live
VIZ_DIR    = Path("../results/viz_fixed_5").resolve()                             # visualizations (now grouped by k<K>)
METRICS_DIR= Path("../results/metrics_fixed_5").resolve()                         # per-class CSVs (grouped by k<K>)
MODEL_NAME = "google/owlv2-large-patch14-ensemble"
# DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Single operating point
IOU_MATCH  = 0.30        # IoU threshold for TP/FN (coverage@0.5 in your headers originally)
TOP_K      = 15          # optional cap for metrics path (keeps top 15 after NMS)
MIN_AREA   = 0.0         # don't drop small boxes up-front (set >0 if needed)

# Visualization uses the same τ and NMS as metrics
TOP_K_VIS  = 30

# Tiling (same as your miner)
PATCH, OVERLAP = 1008, 500
STRIDE, CORE   = PATCH-OVERLAP, 250
TILE_EXCEPT    = {"group_of_trees"}  # case-insensitive

# Groups for RELAXED evaluation (names must match your pos_*.pt 'class' fields)
CLASS_GROUPS_RAW: Dict[str, List[str]] = {
    "building":   ["house", "factory", "shed"],
    "vegetation": ["single_tree", "group_of_trees"],
    "burial":     ["Mound_with_Headstone", "Headstone_without_Mound"],
    "polytunnel": ["polytunnel_with_cover", "polytunnel_no_cover"],
    "field":      ["with_crop", "without_crop"],
}

CLASS_GROUPS_ID: Dict[str, int] = {
    "burial": 0,
    "vegetation": 1,
    "polytunnel": 2,
    "building": 3,
    "field": 4,
}

CLASS_NAMES = [
    'Headstone_without_Mound',
    'Mound_with_Headstone',
    'factory',
    'group_of_trees',
    'house',
    'polytunnel_no_cover',
    'polytunnel_with_cover',
    'single_tree',
    'with_crop',
    'without_crop']

def run(args):
    if args.eval_sample:
        SRC_ROOT = Path("../dataset/sample_data").resolve()  # dataset: class/{images,labels}
    else:
        SRC_ROOT = Path("/home/dromii_shared/obstacle_subclass").resolve()

    for cname in CLASS_NAMES:
        if args.eval_sample:
            img_dir = SRC_ROOT / "images"
        else:
            img_dir = SRC_ROOT / cname / "images"

        do_tiles = (cname.lower() not in {s.lower() for s in TILE_EXCEPT})

        unseen = []
        for ext in ("*.jpg", "*.JPG", "*.png", "*.PNG", "*.jpeg", "*.JPEG", "*.tif", "*.tiff"):
            unseen += [p for p in img_dir.glob(ext)]

        unseen = sorted(unseen)

        for img_path in unseen:
            img = load_image(img_path)

            npz_file = img_path.with_suffix(".npz")

            if npz_file.exists():
                print(f'{npz_file.name} embedding already exists.')
            else:
                print(f'{npz_file.name} embedding extract.')
                boxes, embs = run_detector_with_tiling(img, do_tiles)
                np.savez(npz_file, boxes=boxes, embs=embs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-seed', "--seed", type=int, default=42)
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-t', "--tau", type=float, default=0.95)
    parser.add_argument('-nt', "--nms_iou", type=float, default=0.10)
    parser.add_argument('-p', "--proto", type=str, default='topk_avg', help="['topk_avg', 'topk_raw', 'topk_cluster']")
    parser.add_argument('-nc', "--num_clusters", type=int, default=4)
    parser.add_argument('-sample', "--eval_sample", action='store_true')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    run(args)