#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, csv, random
from pathlib import Path
from typing import Dict, List, Tuple, Any, Iterable, Union
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import torch
from transformers import Owlv2Processor, Owlv2ForObjectDetection

from utils.infer_utils import *
from utils.eval_utils import *

MODEL_NAME = "google/owlv2-large-patch14-ensemble"
# DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# Single operating point
TAU        = 0.91        # cosine similarity threshold to prototype
IOU_MATCH  = 0.30        # IoU threshold for TP/FN (coverage@0.5 in your headers originally)
NMS_IOU    = 0.10        # NMS IoU for both metrics and viz
TOP_K      = 15          # optional cap for metrics path (keeps top 15 after NMS)
MIN_AREA   = 0.0         # don't drop small boxes up-front (set >0 if needed)

# Visualization uses the same τ and NMS as metrics
TAU_VIZ    = TAU
NMS_IOU_VIS= NMS_IOU
TOP_K_VIS  = 0           # 0 => no top-k truncation in drawings

# Tiling (same as your miner)
PATCH, OVERLAP = 1008, 500
STRIDE, CORE   = PATCH-OVERLAP, 250
TILE_EXCEPT    = {"group_of_trees"}  # case-insensitive


proc = Owlv2Processor.from_pretrained(MODEL_NAME)
model = Owlv2ForObjectDetection.from_pretrained(MODEL_NAME).to(DEVICE).eval()


@torch.no_grad()
def infer_boxes_and_embs(img: Image.Image):
    inp = proc(images=img, return_tensors="pt").to(DEVICE)
    fmap = model.image_embedder(inp.pixel_values)[0]

    B, h, w, D = fmap.shape
    feats = fmap.reshape(1, h * w, D)

    pred = model.box_predictor(feats, feature_map=fmap)[0].detach().cpu().numpy()
    _, cls = model.class_predictor(feats)

    boxes = np.clip(boxes_cxcywh_to_xyxy_norm(pred), 0.0, 1.0)
    embs = l2norm_t(cls[0].float(), dim=-1).cpu().numpy().astype(np.float32)
    return boxes, embs


def run_detector_with_tiling(img, do_tiles=True):
    W, H = img.size
    all_boxes = []
    all_embs = []

    # full
    b, e = infer_boxes_and_embs(img)
    all_boxes.append(b)
    all_embs.append(e)

    # tiles
    if do_tiles:
        xs = list(range(0, max(W - PATCH, 0) + 1, STRIDE))
        ys = list(range(0, max(H - PATCH, 0) + 1, STRIDE))

        if W > PATCH and xs[-1] != W - PATCH:
            xs.append(W - PATCH)

        if H > PATCH and ys[-1] != H - PATCH:
            ys.append(H - PATCH)

        if W <= PATCH:
            xs = [0]

        if H <= PATCH:
            ys = [0]

        for y0 in ys:
            for x0 in xs:
                tile = img.crop((x0, y0, x0 + PATCH, y0 + PATCH))
                tb, te = infer_boxes_and_embs(tile)
                if tb.shape[0] == 0:
                    continue

                px = np.stack([tb[:, 0] * PATCH + x0, tb[:, 1] * PATCH + y0,
                               tb[:, 2] * PATCH + x0, tb[:, 3] * PATCH + y0], axis=1)
                gb = px / np.array([W, H, W, H], np.float32)
                cx = (tb[:, 0] + tb[:, 2]) * 0.5 * PATCH
                cy = (tb[:, 1] + tb[:, 3]) * 0.5 * PATCH
                in_core = (cx >= CORE) & (cx <= PATCH - CORE) & (cy >= CORE) & (cy <= PATCH - CORE)
                if in_core.any():
                    gb = gb[in_core]
                    te = te[in_core]
                    all_boxes.append(gb)
                    all_embs.append(te)

    if len(all_boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0, 1280), np.float32)

    B = np.concatenate(all_boxes, 0)
    E = np.concatenate(all_embs, 0)
    if MIN_AREA > 0.0 and len(B) > 0:
        areas = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
        keep = np.where(areas >= MIN_AREA)[0]
        B = B[keep]
        E = E[keep]
    return B, E


def infer_boxes_and_embs_gpu(img: Image.Image, device="cuda"):
    inp = proc(images=img, return_tensors="pt").to(device)
    fmap = model.image_embedder(inp.pixel_values)[0]  # B, H, W, D
    B, h, w, D = fmap.shape
    feats = fmap.reshape(1, h * w, D)

    pred = model.box_predictor(feats, feature_map=fmap)[0]  # GPU tensor
    _, cls = model.class_predictor(feats)

    # boxes = torch.tensor(boxes_cxcywh_to_xyxy_norm(pred.detach().cpu().numpy()),
    #                      device=device, dtype=torch.float32)

    boxes = boxes_cxcywh_to_xyxy_norm_tensor(pred)

    embs = l2norm_t(cls[0].float(), dim=-1)  # 이미 GPU
    return boxes, embs


def run_detector_with_tiling_gpu(img, do_tiles=True, device="cuda"):
    W, H = img.size
    all_boxes = []
    all_embs = []

    # full image
    b, e = infer_boxes_and_embs_gpu(img, device)
    all_boxes.append(b)
    all_embs.append(e)

    # tiles
    if do_tiles:
        xs = list(range(0, max(W - PATCH, 0) + 1, STRIDE))
        ys = list(range(0, max(H - PATCH, 0) + 1, STRIDE))
        if W > PATCH and xs[-1] != W - PATCH:
            xs.append(W - PATCH)
        if H > PATCH and ys[-1] != H - PATCH:
            ys.append(H - PATCH)
        if W <= PATCH:
            xs = [0]
        if H <= PATCH:
            ys = [0]

        xs = torch.tensor(xs, device=device)
        ys = torch.tensor(ys, device=device)

        for y0 in ys:
            for x0 in xs:
                tile = img.crop((x0.item(), y0.item(), x0.item() + PATCH, y0.item() + PATCH))
                tb, te = infer_boxes_and_embs_gpu(tile, device)
                if tb.shape[0] == 0:
                    continue

                px = torch.stack([tb[:, 0] * PATCH + x0, tb[:, 1] * PATCH + y0,
                                  tb[:, 2] * PATCH + x0, tb[:, 3] * PATCH + y0], dim=1)
                gb = px / torch.tensor([W, H, W, H], device=device, dtype=torch.float32)

                cx = (tb[:, 0] + tb[:, 2]) * 0.5 * PATCH
                cy = (tb[:, 1] + tb[:, 3]) * 0.5 * PATCH
                in_core = (cx >= CORE) & (cx <= PATCH - CORE) & (cy >= CORE) & (cy <= PATCH - CORE)

                if in_core.any():
                    gb = gb[in_core]
                    te = te[in_core]
                    all_boxes.append(gb)
                    all_embs.append(te)

    if len(all_boxes) == 0:
        B = torch.zeros((0, 4), device=device)
        E = torch.zeros((0, 1280), device=device)
    else:
        B = torch.cat(all_boxes, dim=0)
        E = torch.cat(all_embs, dim=0)
        if MIN_AREA > 0.0 and len(B) > 0:
            areas = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
            keep = torch.nonzero(areas >= MIN_AREA).squeeze(1)
            B = B[keep]
            E = E[keep]

    return B, E
