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

def run(args, splits, K, fold_idx):
    if args.eval_sample:
        SRC_ROOT = Path("../dataset/sample_data").resolve()  # dataset: class/{images,labels}
    else:
        SRC_ROOT = Path("/home/dromii_shared/obstacle_subclass").resolve()

    TAU = args.tau  # cosine similarity threshold to prototype
    TAU_VIZ = TAU
    NMS_IOU = args.nms_iou  # NMS IoU for both metrics and viz
    NMS_IOU_VIS = NMS_IOU

    base_viz = VIZ_DIR / f"k{K}"
    base_metrics = METRICS_DIR / f"k{K}"
    ensure_dirs(base_viz, base_metrics)

    # Build per-class prototypes from TRAIN(80%) using top-K per-GT
    # class_protos: average prototype per class among top-K per GT
    class_protos = build_class_protos_topk(packs, K=K, splits=splits, args=args)
    class_names = sorted(class_protos.keys())
    if not class_names:
        print(f"[K={K}] No classes with prototypes found.")
        return

    if args.proto == 'topk_avg':
        P = np.stack([class_protos[c] for c in class_names], 0)  # [C,D] (L2)


    name_to_idx = {c: i for i, c in enumerate(class_names)}

    # Build groups (RELAXED) as indices over class_names
    groups_resolved = resolve_groups(packs, CLASS_GROUPS_RAW)
    group_to_member_ix = {
        g: [name_to_idx[c] for c in members if c in name_to_idx]
        for g, members in groups_resolved.items()
    }

    # class -> union of group members it belongs to
    class_to_relaxed_members: Dict[int, List[int]] = defaultdict(list)

    for _, member_ix in group_to_member_ix.items():
        for ix in member_ix:
            class_to_relaxed_members[ix].extend(member_ix)

    for k_, v in class_to_relaxed_members.items():
        class_to_relaxed_members[k_] = sorted(list(set(v)))

    # Colors
    color_palette = [
        (255, 99, 71), (135, 206, 250), (60, 179, 113), (238, 130, 238),
        (255, 215, 0), (0, 191, 255), (255, 165, 0), (106, 90, 205),
        (220, 20, 60), (72, 209, 204), (154, 205, 50), (199, 21, 133)
    ]
    name_to_color = {name: color_palette[i % len(color_palette)] for i, name in enumerate(class_names)}

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()

    # Per-class accumulators (single row per class per mode)
    strict_rows: Dict[str, Dict[str, int]] = {c: init_res_row() for c in class_names}
    relaxed_rows: Dict[str, Dict[str, int]] = {c: init_res_row() for c in class_names}

    # NEW: AP accumulators (preds + gts per class)
    ap_pred_strict: Dict[str, List[Tuple[str, float, np.ndarray]]] = {c: [] for c in class_names}
    ap_pred_relaxed: Dict[str, List[Tuple[str, float, np.ndarray]]] = {c: [] for c in class_names}
    gts_by_image: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in class_names}

    # inference main loop
    tot_ap_result = {}
    for cname in class_names:
        group_name = next(group for group, members in CLASS_GROUPS_RAW.items() if cname in members)
        group_id = CLASS_GROUPS_ID[group_name]

        print(f"\n[K={K}] [Fold={fold_idx}] [eval] class={cname}")
        class_id = name_to_idx[cname]
        allowed_strict = [class_id]
        allowed_relaxed = class_to_relaxed_members.get(class_id, [class_id])

        obj = packs[cname]
        train_imgs, test_imgs = splits[cname]

        if args.eval_sample:
            img_dir = SRC_ROOT / "images"
            lbl_dir = SRC_ROOT / "labels"
        else:
            img_dir = SRC_ROOT / cname / "images"
            lbl_dir = SRC_ROOT / cname / "labels"

        do_tiles = (cname.lower() not in {s.lower() for s in TILE_EXCEPT})

        # collect unseen images (20% TEST)
        unseen = []
        for ext in ("*.jpg", "*.JPG", "*.png", "*.PNG", "*.jpeg", "*.JPEG", "*.tif", "*.tiff"):
            if args.eval_sample:
                unseen += [p for p in img_dir.glob(ext)]
            else:
                unseen += [p for p in img_dir.glob(ext) if str(p) in test_imgs]

        unseen = sorted(unseen)
        (base_viz / "STRICT" / cname).mkdir(parents=True, exist_ok=True)
        (base_viz / "RELAXED" / cname).mkdir(parents=True, exist_ok=True)

        for img_path in unseen:
            img_id = img_path.name
            img = load_image(img_path)

            raw_gt = read_gt_yolo(lbl_dir / f"{img_path.stem}.txt")

            if args.eval_sample:
                gt = raw_gt[raw_gt[:, 0] == group_id]
                if gt.shape[0] == 0:
                    continue
            else:
                gt = raw_gt

            gt_xyxy = boxes_cxcywh_to_xyxy_norm(gt[:, 1:5]) if gt.shape[0] else np.zeros((0, 4), np.float32)

            gts_by_image[cname][img_id] = gt_xyxy

            npz_file = img_path.with_suffix(".npz")

            if npz_file.exists():
                # print(f'{npz_file.name} embedding already exists.')
                data = np.load(npz_file)
                boxes = data["boxes"]
                embs = data["embs"]
            else:
                print(f'{npz_file.name} embedding extract.')
                boxes, embs = run_detector_with_tiling(img, do_tiles)
                np.savez(npz_file, boxes=boxes, embs=embs)

            ## for GPU computation
            # tensor_file = img_path.with_suffix(".pt")
            #
            # if tensor_file.exists():
            #     data = torch.load(tensor_file, map_location=DEVICE)
            #     boxes = data["boxes"]
            #     embs = data["embs"]
            # else:
            #     boxes, embs = run_detector_with_tiling_gpu(img, do_tiles, device=DEVICE)
            #     torch.save({"boxes": boxes, "embs": embs}, tensor_file)

            if len(embs) == 0:
                # still count image/gt
                for row in (strict_rows[cname], relaxed_rows[cname]):
                    row["images"] += 1
                    row["total_gt"] += len(gt_xyxy)

                print(f"[K={K}] [{cname}/{img_path.name}] props=0")
                continue

            # cosine to all prototypes
            E = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
            if args.proto == 'topk_avg':
                Pmat = P
            else:
                Pmat = class_protos[cname]

            S = cosine_mat(E, Pmat)  # [N,C]

            # -- STRICT --
            if args.proto == 'topk_avg':
                s_strict, _ = mask_scores(S, allowed_strict)
            else:
                s_strict = np.max(S, axis=1)

            # For single-point metrics (τ + NMS + TOP_K)
            keep_tau = np.where(s_strict >= TAU)[0]
            pb, ps = (
                boxes[keep_tau], s_strict[keep_tau]) \
                if keep_tau.size > 0 else (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
            if len(pb) > 0:
                kept = nms_xyxy(pb, ps, NMS_IOU)
                pb, ps = pb[kept], ps[kept]
                if TOP_K and len(ps) > TOP_K:
                    topk = ps.argsort()[::-1][:TOP_K]
                    pb, ps = pb[topk], ps[topk]

            tp, fp, fn, cov = match_and_score(pb, ps, gt_xyxy, IOU_MATCH)

            R = strict_rows[cname]
            R["TP"] += tp
            R["FP"] += fp
            R["FN"] += fn
            R["covered"] += cov
            R["total_gt"] += len(gt_xyxy)
            R["images"] += 1
            R["fp_count"] += fp

            # For AP: use ALL predictions after NMS (no τ filter, no TOP_K)
            if len(boxes) > 0:
                kept_all = nms_xyxy(boxes, s_strict, NMS_IOU) if len(boxes) > 0 else []
                if kept_all:
                    b_all = boxes[kept_all]
                    s_all = s_strict[kept_all]
                    for b_, s_ in zip(b_all, s_all):
                        ap_pred_strict[cname].append((img_id, float(s_), b_.astype(np.float32)))
            #
            # # -- RELAXED --
            # s_relaxed, _ = mask_scores(S, allowed_relaxed)
            #
            # gkeep = np.where(s_relaxed >= TAU)[0]
            # gb, gs = (
            #     boxes[gkeep], s_relaxed[gkeep]) \
            #     if gkeep.size > 0 else (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
            #
            # if len(gb) > 0:
            #     kept = nms_xyxy(gb, gs, NMS_IOU)
            #     gb, gs = gb[kept], gs[kept]
            #     if TOP_K and len(gs) > TOP_K:
            #         gtop = gs.argsort()[::-1][:TOP_K]
            #         gb, gs = gb[gtop], gs[gtop]
            #
            # tp, fp, fn, cov = match_and_score(gb, gs, gt_xyxy, IOU_MATCH)
            # R = relaxed_rows[cname]
            # R["TP"] += tp
            # R["FP"] += fp
            # R["FN"] += fn
            # R["covered"] += cov
            # R["total_gt"] += len(gt_xyxy)
            # R["images"] += 1
            # R["fp_count"] += fp
            #
            # # AP relaxed: ALL preds after NMS (no τ, no TOP_K)
            # if len(boxes) > 0:
            #     kept_all = nms_xyxy(boxes, s_relaxed, NMS_IOU) if len(boxes) > 0 else []
            #     if kept_all:
            #         b_all = boxes[kept_all]
            #         s_all = s_relaxed[kept_all]
            #         for b_, s_ in zip(b_all, s_all):
            #             ap_pred_relaxed[cname].append((img_id, float(s_), b_.astype(np.float32)))
            #
            # # ---- sanity print ----
            # print(f"[K={K}] [{cname}/{img_path.name}] props={len(embs)} "
            #       f"max_strict={s_strict.max():.3f}  >={TAU:.2f}(strict)={(s_strict >= TAU).sum()}  "
            #       f"max_relaxed={s_relaxed.max():.3f} >={TAU:.2f}(relaxed)={(s_relaxed >= TAU).sum()}")

            # # ---------- VISUALIZE (STRICT) ----------
            # keep_v = np.where(s_strict >= TAU_VIZ)[0]
            # vb, vs = (boxes[keep_v], s_strict[keep_v]) if keep_v.size > 0 else (
            # np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
            # if len(vb) > 0:
            #     kept = nms_xyxy(vb, vs, NMS_IOU_VIS)
            #     vb, vs = vb[kept], vs[kept]
            #     if TOP_K_VIS and len(vs) > TOP_K_VIS:
            #         topk = vs.argsort()[::-1][:TOP_K_VIS]
            #         vb, vs = vb[topk], vs[topk]
            #
            # img_s = img.copy()
            # draw = ImageDraw.Draw(img_s)
            # W, H = img_s.size
            #
            # # GT in green
            # for g in gt_xyxy:
            #     x1, y1, x2, y2 = (g * np.array([W, H, W, H], np.float32)).tolist()
            #     draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
            #     draw.text((x1, max(0, y1 - 16)), "GT", fill=(0, 255, 0), font=font)
            #
            # if len(vb) == 0:
            #     img_s = draw_top1_fallback(img_s, boxes, s_strict, TAU_VIZ, font, color=(255, 0, 0))
            # else:
            #     for b, s in zip(vb, vs):
            #         x1, y1, x2, y2 = (b * np.array([W, H, W, H], np.float32)).tolist()
            #         draw.rectangle([x1, y1, x2, y2], outline=(255, 165, 0), width=3)
            #         draw.text((x1, max(0, y1 - 16)), f"{cname}:{s:.2f}", fill=(255, 165, 0), font=font)
            #
            # (base_viz / "STRICT" / cname).mkdir(parents=True, exist_ok=True)
            # img_s.save(base_viz / "STRICT" / cname / f"{img_path.stem}__tau{TAU_VIZ:.2f}_nms{NMS_IOU_VIS:.2f}.jpg")

            # # ---------- VISUALIZE_modified by Gyue (STRICT) ----------
            if args.visualization:
                keep_v = np.where(s_strict >= TAU_VIZ)[0]
                vb, vs = (boxes[keep_v], s_strict[keep_v]) if keep_v.size > 0 else (
                    np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
                )
                if len(vb) > 0:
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
                    img_s.save(base_viz / "STRICT" / cname / f"{img_path.stem}_{args.proto}_tau{TAU_VIZ:.2f}_nms{NMS_IOU_VIS:.2f}.jpg")

    #         # ---------- VISUALIZE (RELAXED) ----------
    #         gkeep_v = np.where(s_relaxed >= TAU_VIZ)[0]
    #         gbv, gsv = (boxes[gkeep_v], s_relaxed[gkeep_v]) if gkeep_v.size > 0 else (
    #         np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
    #         if len(gbv) > 0:
    #             kept = nms_xyxy(gbv, gsv, NMS_IOU_VIS)
    #             gbv, gsv = gbv[kept], gsv[kept]
    #             if TOP_K_VIS and len(gsv) > TOP_K_VIS:
    #                 gtop = gsv.argsort()[::-1][:TOP_K_VIS]
    #                 gbv, gsv = gbv[gtop], gsv[gtop]
    #
    #         img_r = img.copy()
    #         draw = ImageDraw.Draw(img_r)
    #         for g in gt_xyxy:
    #             x1, y1, x2, y2 = (g * np.array([W, H, W, H], np.float32)).tolist()
    #             draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
    #             draw.text((x1, max(0, y1 - 16)), "GT", fill=(0, 255, 0), font=font)
    #
    #         if len(gbv) == 0:
    #             img_r = draw_top1_fallback(img_r, boxes, s_relaxed, TAU_VIZ, font, color=(135, 0, 200))
    #         else:
    #             for b, s in zip(gbv, gsv):
    #                 x1, y1, x2, y2 = (b * np.array([W, H, W, H], np.float32)).tolist()
    #                 draw.rectangle([x1, y1, x2, y2], outline=(0, 191, 255), width=3)
    #                 draw.text((x1, max(0, y1 - 16)), f"relaxed:{s:.2f}", fill=(0, 191, 255), font=font)
    #
    #         (base_viz / "RELAXED" / cname).mkdir(parents=True, exist_ok=True)
    #         img_r.save(base_viz / "RELAXED" / cname / f"{img_path.stem}__tau{TAU_VIZ:.2f}_nms{NMS_IOU_VIS:.2f}.jpg")
    #
        # ----- Compute AP@0.5 per class (STRICT/RELAXED) -----
        ap50_strict = compute_ap50(ap_pred_strict[cname], gts_by_image[cname], IOU_MATCH)
        tot_ap_result[cname] = ap50_strict
    #     ap50_relaxed = compute_ap50(ap_pred_relaxed[cname], gts_by_image[cname], IOU_MATCH)
    #
        # # ----- Write per-class CSVs (one row at τ + ap50) -----
        # def write_csv(kind: str, row: Dict[str, int], ap50_value: float):
        #     outp = (base_metrics / kind / f"{cname}.csv")
        #     outp.parent.mkdir(parents=True, exist_ok=True)
        #     cov, fppi, prec, rec, f1 = metrics_from_row(row)
        #     with outp.open("w", newline="") as f:
        #         w = csv.writer(f)
        #         w.writerow(["tau", "coverage@0.5", "fppi", "precision", "recall", "f1@0.5", "ap50", "tp", "fp", "fn",
        #                     "total_gt", "images", "nms_iou", "K_per_GT"])
        #         w.writerow([f"{TAU:.2f}", f"{cov:.6f}", f"{fppi:.6f}", f"{prec:.6f}", f"{rec:.6f}", f"{f1:.6f}",
        #                     f"{ap50_value:.6f}", row["TP"], row["FP"], row["FN"], row["total_gt"], row["images"],
        #                     f"{NMS_IOU:.2f}", K])
        #     print(f"[K={K}] [saved] {kind} metrics -> {outp}")
        #
        # write_csv("STRICT", strict_rows[cname], ap50_strict)

    def write_csv_tot(kind, row_dict, ap50_dict):
        if args.proto == 'topk_cluster':
            outp = (base_metrics / kind / f"K_{K}_{args.proto}_C_{args.num_clusters}_ap50_total.csv")
        else:
            outp = (base_metrics / kind / f"K_{K}_{args.proto}_ap50_total.csv")

        outp.parent.mkdir(parents=True, exist_ok=True)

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
                w.writerow([f"{cname}", f"{fold_idx}", f"{TAU:.2f}", f"{cov:.6f}", f"{fppi:.6f}", f"{prec:.6f}", f"{rec:.6f}", f"{f1:.6f}",
                            f"{ap50_value:.6f}", row["TP"], row["FP"], row["FN"], row["total_gt"], row["images"],
                            f"{NMS_IOU:.2f}", K])

        if args.proto == 'topk_cluster':
            print(f"Per-class ap results for K_{K}_{args.proto}_C_{args.num_clusters}_fold_{fold_idx} [saved] {kind} metrics -> {outp}")
        else:
            print(f"Per-class ap results for K_{K}_{args.proto}_fold_{fold_idx} [saved] {kind} metrics -> {outp}")

    write_csv_tot("STRICT", strict_rows, tot_ap_result)
    #     write_csv("RELAXED", relaxed_rows[cname], ap50_relaxed)
    #
    #
    # def write_map_summary(kind: str, ap_dict: Dict[str, float]):
    #     outp = (base_metrics / kind / "mAP50_summary.csv")
    #     classes = sorted(ap_dict.keys())
    #     vals = [ap_dict[c] for c in classes]
    #     mean_ap = float(np.mean(vals)) if vals else 0.0
    #     outp.parent.mkdir(parents=True, exist_ok=True)
    #     with outp.open("w", newline="") as f:
    #         w = csv.writer(f)
    #         w.writerow(["class", "ap50"])
    #         for c in classes:
    #             w.writerow([c, f"{ap_dict[c]:.6f}"])
    #         w.writerow(["mean", f"{mean_ap:.6f}"])
    #     print(f"[K={K}] [saved] {kind} mAP50={mean_ap:.6f} -> {outp}")
    #
    # ap_strict_all = {c: compute_ap50(ap_pred_strict[c], gts_by_image[c], IOU_MATCH) for c in class_names}
    # ap_relaxed_all = {c: compute_ap50(ap_pred_relaxed[c], gts_by_image[c], IOU_MATCH) for c in class_names}
    # write_map_summary("STRICT", ap_strict_all)
    # write_map_summary("RELAXED", ap_relaxed_all)
    #
    # print(f"\n[K={K}] Done. Per-class CSVs -> '{base_metrics}/STRICT|RELAXED', visuals -> '{base_viz}/STRICT|RELAXED'.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-seed', "--seed", type=int, default=42)
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-t', "--tau", type=float, default=0.95)
    parser.add_argument('-nt', "--nms_iou", type=float, default=0.10)
    parser.add_argument('-p', "--proto", type=str, default='topk_avg', help="['topk_avg', 'topk_raw', 'topk_cluster']")
    parser.add_argument('-nc', "--num_clusters", type=int, default=4)
    parser.add_argument('-sample', "--eval_sample", action='store_true')
    parser.add_argument('-fcv', "--fold_cv", action='store_true')
    parser.add_argument('-vis', "--visualization", action='store_true')
    args = parser.parse_args()

    # args.eval_sample = True
    # args.fold_cv = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    # Prototype setting: take top-K IoU embeddings **per GT** from the TRAIN (80%) images
    PROTO_TOP_PER_GT: Union[int, List[int]] = [1, 2, 3, 4, 5]
    Ks: Iterable[int] = PROTO_TOP_PER_GT if isinstance(PROTO_TOP_PER_GT, (list, tuple)) else [int(PROTO_TOP_PER_GT)]

    print(f"Load Class Embedding Vectors\n")
    packs = load_pos_packs(OUT_IDX)

    # Build per-class splits (80/20) once
    if args.fold_cv:
        print(f"Data split for 5-fold cross validation\n")
        splits = create_5fold_splits(packs)
        for fold_idx, split in splits.items():
            print(f"Evaluation for fold: {fold_idx}")
            for k in Ks:
                run(args, split, k, fold_idx)

            ######################################
            # args.proto = "topk_raw"
            # for k in Ks:
            #     run(args, split, k, fold_idx)

            # args.proto = 'topk_cluster'
            # cluster_list = [20]
            # for cluster in cluster_list:
            #     args.num_clusters = cluster
            #     for k in Ks:
            #         run(args, split, k, fold_idx)
    else:
        print(f"Data split for simple evaluation\n")
        splits = split_per_class_80_20(packs)
        for k in Ks:
            run(args, splits, k, fold_idx=5)

        ######################################
        # args.proto = "topk_raw"
        # for k in Ks:
        #     run(args, splits, k, fold_idx=5)

        # args.proto = 'topk_cluster'
        # cluster_list = [15, 20]
        # for cluster in cluster_list:
        #     args.num_clusters = cluster
        #     for k in Ks:
        #         run(args, splits, k, fold_idx=5)






