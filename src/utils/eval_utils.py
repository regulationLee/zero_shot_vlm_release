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


def draw_top1_fallback_scale(img: Image.Image, boxes: np.ndarray, scores: np.ndarray, tau: float, font, color=(255,0,0)):
    if scores.size == 0 or len(boxes) == 0:
        return img

    # 768x768로 리사이징 (OwlV2 비율 유지 padding 포함)
    orig_w, orig_h = img.size
    target_size = 768
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2

    img_resized = img.resize((new_w, new_h), resample=Image.BILINEAR)
    img_resized_padded = Image.new("RGB", (target_size, target_size), (0,0,0))
    img_resized_padded.paste(img_resized, (pad_left, pad_top))

    # top-1 fallback
    j = int(scores.argmax())
    b, s = boxes[j], float(scores[j])

    # 좌표를 리사이즈된 이미지 기준으로 변환
    x1 = b[0] * new_w + pad_left
    y1 = b[1] * new_h + pad_top
    x2 = b[2] * new_w + pad_left
    y2 = b[3] * new_h + pad_top

    draw = ImageDraw.Draw(img_resized_padded)
    draw_box_with_text(draw, np.array([x1, y1, x2, y2]), f"top:{s:.2f} (<{tau:.2f})", color)
    # dr.rectangle([x1, y1, x2, y2], outline=color, width=2)
    # dr.text((x1, max(0,y1-16)), f"top:{s:.2f} (<{tau:.2f})", fill=color, font=font)

    return img_resized_padded



def resize_with_padding(img: Image.Image, target_size=(768, 768)):
    ow, oh = img.size
    tw, th = target_size
    scale = min(tw / ow, th / oh)
    new_w, new_h = int(ow * scale), int(oh * scale)
    img_resized = img.resize((new_w, new_h))

    # 패딩 이미지 생성
    img_padded = Image.new("RGB", (tw, th), (0, 0, 0))
    pad_x = (tw - new_w) // 2
    pad_y = (th - new_h) // 2
    img_padded.paste(img_resized, (pad_x, pad_y))

    return img_padded, scale, pad_x, pad_y


# --- 박스 좌표를 padded 이미지 기준으로 변환 ---
def scale_boxes_to_padded_image(boxes, orig_size, scale, pad_x, pad_y):
    ow, oh = orig_size
    boxes_scaled = boxes.copy()
    boxes_scaled[:, [0, 2]] = boxes[:, [0, 2]] * ow * scale + pad_x
    boxes_scaled[:, [1, 3]] = boxes[:, [1, 3]] * oh * scale + pad_y
    return boxes_scaled


def draw_box_with_text(draw, box, text, color):
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()

    x1, y1, x2, y2 = box.tolist()
    # 박스 그리기
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    # 텍스트 배경
    # text_size = font.getsize(text)
    bbox = font.getbbox(text)  # (left, top, right, bottom)
    text_size = (bbox[2] - bbox[0], bbox[3] - bbox[1])
    draw.rectangle([x1, max(0, y1 - text_size[1]), x1 + text_size[0], y1], fill=color)
    # 텍스트 하얀색
    draw.text((x1, max(0, y1 - text_size[1])), text, fill=(255,255,255), font=font)

