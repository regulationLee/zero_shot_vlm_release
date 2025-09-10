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

IOU_MATCH=0.30

# ========= Metrics helpers =========
def mask_scores(S: np.ndarray, allowed_ix: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    if not allowed_ix:
        return np.full((S.shape[0],), -1e9, dtype=np.float32), np.full((S.shape[0],), -1, dtype=np.int32)

    S_masked = S.copy()
    disallowed = np.ones(S.shape[1], dtype=bool)
    disallowed[allowed_ix] = False
    S_masked[:, disallowed] = -1e9
    s_max = S_masked.max(axis=1)
    pl = S_masked.argmax(axis=1)
    return s_max, pl

def match_and_score(pb, ps, gt_boxes, iou_thr):
    if len(pb)==0 and len(gt_boxes)==0: return 0,0,0,0
    if len(pb)==0: return 0,0,len(gt_boxes),0
    if len(gt_boxes)==0: return 0,len(pb),0,0
    order=ps.argsort()[::-1]; pb=pb[order]
    ious=iou_xyxy(pb,gt_boxes); matched=set(); tp=fp=0
    for p in range(len(pb)):
        g=int(np.argmax(ious[p]))
        if ious[p,g]>=iou_thr and g not in matched:
            matched.add(g); tp+=1
        else:
            fp+=1
    fn=len(gt_boxes)-len(matched); covered=len(matched)
    return tp,fp,fn,covered

def init_res_row():
    return {"TP":0,"FP":0,"FN":0,"covered":0,"total_gt":0,"images":0,"fp_count":0}

def metrics_from_row(R):
    TP,FP,FN = R["TP"],R["FP"],R["FN"]
    prec = TP/(TP+FP) if (TP+FP)>0 else 0.0
    rec  = TP/(TP+FN) if (TP+FN)>0 else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
    cov  = R["covered"]/R["total_gt"] if R["total_gt"]>0 else 0.0
    fppi = R["fp_count"]/R["images"] if R["images"]>0 else 0.0
    return cov, fppi, prec, rec, f1

def ensure_dirs(base_viz: Path, base_metrics: Path):
    base_viz.mkdir(parents=True, exist_ok=True)
    (base_viz/"STRICT").mkdir(parents=True, exist_ok=True)
    (base_viz/"RELAXED").mkdir(parents=True, exist_ok=True)
    base_metrics.mkdir(parents=True, exist_ok=True)
    (base_metrics/"STRICT").mkdir(parents=True, exist_ok=True)
    (base_metrics/"RELAXED").mkdir(parents=True, exist_ok=True)

# ----- AP@0.5 helpers -----
def compute_ap50(preds: List[Tuple[str, float, np.ndarray]],
                 gts_per_image: Dict[str, np.ndarray],
                 iou_thr: float = IOU_MATCH) -> float:
    """
    preds: list of (img_id, score, box[4]) with boxes in [0,1] xyxy
    gts_per_image: img_id -> array [G,4] in [0,1] xyxy
    Returns AP at the given IoU threshold using continuous interpolation.
    """
    if not preds:
        return 0.0
    # sort by score desc
    preds_sorted = sorted(preds, key=lambda t: t[1], reverse=True)
    tp = np.zeros(len(preds_sorted), dtype=np.float32)
    fp = np.zeros(len(preds_sorted), dtype=np.float32)

    # per-image matched GT flags
    matched: Dict[str, set] = {}

    total_gts = sum(len(gts_per_image.get(img_id, [])) for img_id in gts_per_image)
    if total_gts == 0:
        return 0.0

    for i, (img_id, score, box) in enumerate(preds_sorted):
        gts = gts_per_image.get(img_id, np.zeros((0,4), np.float32))
        if gts.shape[0] == 0:
            fp[i] = 1.0
            continue
        ious = iou_xyxy(box[None, :], gts).reshape(-1)  # [G]
        g = int(np.argmax(ious))
        if ious[g] >= iou_thr:
            used = matched.setdefault(img_id, set())
            if g not in used:
                tp[i] = 1.0
                used.add(g)
            else:
                fp[i] = 1.0
        else:
            fp[i] = 1.0

    # precision-recall
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / (total_gts + 1e-12)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # AP: integrate precision envelope over recall
    # make precision non-increasing
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i-1] = max(mpre[i-1], mpre[i])
    # sum over recall steps where it increases
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap

# ========= Viz fallback (draw best box even if below tau) =========
def draw_top1_fallback(img, boxes, scores, tau, font, color=(255,0,0)):
    if scores.size == 0 or len(boxes) == 0:
        return img
    j = int(scores.argmax())
    b, s = boxes[j], float(scores[j])
    W, H = img.size
    x1,y1,x2,y2 = (b * np.array([W,H,W,H], np.float32)).tolist()
    dr = ImageDraw.Draw(img)
    dr.rectangle([x1,y1,x2,y2], outline=color, width=2)
    dr.text((x1, max(0,y1-16)), f"top:{s:.2f} (<{tau:.2f})", fill=color, font=font)
    return img
