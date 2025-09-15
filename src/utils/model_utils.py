#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, csv, random
from pathlib import Path
from typing import Dict, List, Tuple, Any, Iterable, Union
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import torchvision

from transformers import Owlv2Processor, Owlv2ForObjectDetection

from utils.infer_utils import *
from utils.eval_utils import *

MODEL_NAME = "google/owlv2-large-patch14-ensemble"
# DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# if torch.backends.mps.is_available():
#     DEVICE = torch.device("mps")
# elif torch.cuda.is_available():
#     DEVICE = torch.device("cuda")
# else:
#     DEVICE = torch.device("cpu")

# Tiling (same as your miner)
PATCH, OVERLAP = 1008, 500
STRIDE, CORE   = PATCH-OVERLAP, 250
TILE_EXCEPT    = {"group_of_trees"}  # case-insensitive


@torch.no_grad()
def infer_boxes_and_embs(img: Image.Image, DEVICE):
    proc = Owlv2Processor.from_pretrained(MODEL_NAME)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL_NAME).to(DEVICE).eval()

    inp = proc(images=img, return_tensors="pt").to(DEVICE)
    fmap = model.image_embedder(inp.pixel_values)[0]

    B, h, w, D = fmap.shape
    feats = fmap.reshape(1, h * w, D)

    pred = model.box_predictor(feats, feature_map=fmap)[0].detach().cpu().numpy()
    _, cls = model.class_predictor(feats)

    boxes = np.clip(boxes_cxcywh_to_xyxy_norm(pred), 0.0, 1.0)
    embs = l2norm_t(cls[0].float(), dim=-1).cpu().numpy().astype(np.float32)
    return boxes, embs


def run_detector_with_tiling(img, MIN_AREA, DEVICE, do_tiles=True):
    W, H = img.size
    all_boxes = []
    all_embs = []

    # full
    b, e = infer_boxes_and_embs(img, DEVICE)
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


def make_backbone(backbone_name: str, num_classes=1):
    name = backbone_name.lower()
    if name == "mobilenet_v3_small":
        m = torchvision.models.mobilenet_v3_small(weights=None)
        in_feat = m.classifier[0].in_features
        m.classifier = nn.Sequential(
            nn.Linear(in_feat, 128),
            nn.Hardswish(),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes)
        )
        return m
    elif name == "resnet18":
        m = torchvision.models.resnet18(weights=None)
        in_feat = m.fc.in_features
        m.fc = nn.Linear(in_feat, num_classes)
        return m
    elif name == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=None)
        in_feat = m.classifier[2].in_features
        m.classifier[2] = nn.Linear(in_feat, num_classes)
        return m
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")