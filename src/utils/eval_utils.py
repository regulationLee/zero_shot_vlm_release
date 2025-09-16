#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, csv, random
from pathlib import Path
from typing import Dict, List, Tuple, Any, Iterable, Union
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import torch
from transformers import Owlv2Processor, Owlv2ForObjectDetection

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
    order=ps.argsort()[::-1]
    pb=pb[order]

    from utils.infer_utils import iou_xyxy
    ious=iou_xyxy(pb,gt_boxes)
    matched=set(); tp=fp=0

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
                 iou_thr: float = 0.3) -> float:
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

        from utils.infer_utils import iou_xyxy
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


def write_csv_tot(
        kind,
        row_dict, ap50_dict,
        g_row_dict, g_ap50_dict,
        g_post_row_dict, g_post_ap50_dict,
        class_names, groups_name,
        args):
    base_metrics = args.metric_dir / f"k{args.K}"

    add_classifier = getattr(args, "binary_classifier", False)
    suffix = f"_classifier_{args.thr_use}.csv" if add_classifier else ".csv"

    if args.proto == 'topk_cluster':
        outp = (base_metrics / kind / f"K_{args.K}_{args.proto}_C_{args.num_clusters}_ap50_total{suffix}")
        outpg = (base_metrics / kind / f"K_{args.K}_{args.proto}_C_{args.num_clusters}_ap50_total_group{suffix}")
        outpg_post = (base_metrics / kind / f"K_{args.K}_{args.proto}_C_{args.num_clusters}_ap50_total_group_post{suffix}")
    else:
        outp = (base_metrics / kind / f"K_{args.K}_{args.proto}_ap50_total{suffix}")
        outpg = (base_metrics / kind / f"K_{args.K}_{args.proto}_ap50_total_group{suffix}")
        outpg_post = (base_metrics / kind / f"K_{args.K}_{args.proto}_ap50_total_group_post{suffix}")

    outp.parent.mkdir(parents=True, exist_ok=True)
    outpg.parent.mkdir(parents=True, exist_ok=True)
    outpg_post.parent.mkdir(parents=True, exist_ok=True)

    # per-class
    if not outp.exists():
        with outp.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Class", "fold_idx", "tau", "coverage@0.5", "fppi", "precision", "recall",
                        "f1@0.5", "ap50", "tp", "fp", "fn", "total_gt", "images",
                        "nms_iou", "K_per_GT"])

    for cname in class_names:
        row = row_dict[cname]
        ap50_value = ap50_dict[cname]
        cov, fppi, prec, rec, f1 = metrics_from_row(row)

        with outp.open("a", newline="") as f:
            w = csv.writer(f)
            w.writerow([f"{cname}", f"{args.fold_idx}", f"{args.tau:.2f}", f"{cov:.6f}", f"{fppi:.6f}", f"{prec:.6f}", f"{rec:.6f}", f"{f1:.6f}",
                        f"{ap50_value:.6f}", row["TP"], row["FP"], row["FN"], row["total_gt"], row["images"],
                        f"{args.nms_iou:.2f}", args.K])

    # per-group
    if not outpg.exists():
        with outpg.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Group", "fold_idx", "tau", "coverage@0.5", "fppi", "precision", "recall",
                        "f1@0.5", "ap50", "tp", "fp", "fn", "total_gt", "images",
                        "nms_iou", "K_per_GT"])

    for gname in groups_name:
        row = g_row_dict[gname]
        ap50_value = g_ap50_dict[gname]
        cov, fppi, prec, rec, f1 = metrics_from_row(row)

        with outpg.open("a", newline="") as f:
            w = csv.writer(f)
            w.writerow([f"{gname}", f"{args.fold_idx}", f"{args.tau:.2f}", f"{cov:.6f}", f"{fppi:.6f}", f"{prec:.6f}", f"{rec:.6f}", f"{f1:.6f}",
                        f"{ap50_value:.6f}", row["TP"], row["FP"], row["FN"], row["total_gt"], row["images"],
                        f"{args.nms_iou:.2f}", args.K])

    # per-group_post
    if not outpg_post.exists():
        with outpg_post.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Group", "fold_idx", "tau", "coverage@0.5", "fppi", "precision", "recall",
                        "f1@0.5", "ap50", "tp", "fp", "fn", "total_gt", "images",
                        "nms_iou", "K_per_GT"])

    for gname in groups_name:
        row = g_post_row_dict[gname]
        ap50_value = g_post_ap50_dict[gname]
        cov, fppi, prec, rec, f1 = metrics_from_row(row)

        with outpg_post.open("a", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [f"{gname}", f"{args.fold_idx}", f"{args.tau:.2f}", f"{cov:.6f}", f"{fppi:.6f}", f"{prec:.6f}",
                 f"{rec:.6f}", f"{f1:.6f}",
                 f"{ap50_value:.6f}", row["TP"], row["FP"], row["FN"], row["total_gt"], row["images"],
                 f"{args.nms_iou:.2f}", args.K])

    if args.proto == 'topk_cluster':
        print(f"Per-class ap results for K_{args.K}_{args.proto}_C_{args.num_clusters}_fold_{args.fold_idx} [saved] {kind} metrics -> {outp}")
    else:
        print(f"Per-class ap results for K_{args.K}_{args.proto}_fold_{args.fold_idx} [saved] {kind} metrics -> {outp}")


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

    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

    # text_size = font.getsize(text)
    bbox = font.getbbox(text)  # (left, top, right, bottom)
    text_size = (bbox[2] - bbox[0], bbox[3] - bbox[1])
    draw.rectangle([x1, max(0, y1 - text_size[1]), x1 + text_size[0], y1], fill=color)

    draw.text((x1, max(0, y1 - text_size[1])), text, fill=(255,255,255), font=font)


def visualize_result(args, img_path, cname, img, gt_xyxy, s_strict, boxes):
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()

    base_viz = args.vis_dir / f"k{args.K}"
    TAU_VIZ = args.tau
    NMS_IOU_VIS = args.nms_iou

    # Visualization uses the same τ and NMS as metrics
    TOP_K_VIS = 30

    keep_v = np.where(s_strict >= TAU_VIZ)[0]
    vb, vs = (boxes[keep_v], s_strict[keep_v]) if keep_v.size > 0 else (
        np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    )
    if len(vb) > 0:
        from utils.infer_utils import iou_xyxy, nms_xyxy
        kept = nms_xyxy(vb, vs, NMS_IOU_VIS)
        vb, vs = vb[kept], vs[kept]
        if TOP_K_VIS and len(vs) > TOP_K_VIS:
            topk = vs.argsort()[::-1][:TOP_K_VIS]
            vb, vs = vb[topk], vs[topk]

    img_s, scale, pad_x, pad_y = resize_with_padding(img, (768, 768))

    gt_scaled = scale_boxes_to_padded_image(gt_xyxy, img.size, scale, pad_x, pad_y)
    vb_scaled = scale_boxes_to_padded_image(vb, img.size, scale, pad_x, pad_y)

    draw = ImageDraw.Draw(img_s)
    W, H = img_s.size

    for g in gt_scaled:
        draw_box_with_text(draw, g, "GT", (0, 255, 0))

    if len(vb_scaled) == 0:
        img_s = draw_top1_fallback_scale(img_s, boxes, s_strict, TAU_VIZ, font, color=(255, 0, 0))
    else:
        for b, s in zip(vb_scaled, vs):
            draw_box_with_text(draw, b, f"{cname}:{s:.2f}", (0, 0, 255))

    (base_viz / "STRICT" / cname).mkdir(parents=True, exist_ok=True)
    if args.proto == 'topk_cluster':
        img_s.save(
            base_viz / "STRICT" / cname / f"{img_path.stem}_{args.proto}_cluster_{args.num_clusters}_tau{TAU_VIZ:.2f}_nms{NMS_IOU_VIS:.2f}.jpg")
    else:
        img_s.save(
            base_viz / "STRICT" / cname / f"{img_path.stem}_{args.proto}_tau{TAU_VIZ:.2f}_nms{NMS_IOU_VIS:.2f}.jpg")
