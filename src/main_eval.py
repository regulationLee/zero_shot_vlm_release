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
from utils.define_class_group import *

# Tiling (same as your miner)
PATCH, OVERLAP = 1008, 500
STRIDE, CORE   = PATCH-OVERLAP, 250
TILE_EXCEPT    = {"group_of_trees"}  # case-insensitive


def run(args, splits):
    if args.eval_sample:
        SRC_ROOT = Path("../dataset/sample_data").resolve()  # dataset: class/{images,labels}
    else:
        SRC_ROOT = Path("/home/dromii_shared/obstacle_subclass").resolve()

    base_viz = args.vis_dir / f"k{args.K}"
    base_metrics = args.metric_dir / f"k{args.K}"
    ensure_dirs(base_viz, base_metrics)

    # Build per-class prototypes from TRAIN(80%) using top-K per-GT
    # class_protos: average prototype per class among top-K per GT
    group_protos, class_protos = build_class_protos_topk(packs, K=args.K, splits=splits, group_name=args.class_groups_raw, args=args)
    class_names = sorted(class_protos.keys())
    if not class_names:
        print(f"[K={args.K}] No classes with prototypes found.")
        return

    if args.proto == 'topk_avg':
        P = np.stack([class_protos[c] for c in class_names], 0)  # [C,D] (L2)

    name_to_idx = {c: i for i, c in enumerate(class_names)}

    # Build groups (RELAXED) as indices over class_names
    groups_resolved = resolve_groups(packs, args.class_groups_raw)
    groups_name = list(groups_resolved.keys())

    # Per-class accumulators (single row per class per mode)
    strict_rows: Dict[str, Dict[str, int]] = {c: init_res_row() for c in class_names}
    group_rows: Dict[str, Dict[str, int]] = {c: init_res_row() for c in groups_name}
    group_post_rows: Dict[str, Dict[str, int]] = {c: init_res_row() for c in groups_name}
    relaxed_rows: Dict[str, Dict[str, int]] = {c: init_res_row() for c in class_names}

    # NEW: AP accumulators (preds + gts per class)
    ap_pred_strict: Dict[str, List[Tuple[str, float, np.ndarray]]] = {c: [] for c in class_names}
    ap_pred_group: Dict[str, List[Tuple[str, float, np.ndarray]]] = {c: [] for c in groups_name}
    ap_pred_group_post: Dict[str, List[Tuple[str, float, np.ndarray]]] = {c: [] for c in groups_name}
    gts_by_image: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in class_names}
    group_gts_by_image: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in groups_name}

    # inference main loop
    tot_ap_result = {}
    g_tot_ap_result = {}
    g_post_tot_ap_result = {}

    #========== generate candidate ==========#
    group_cand = defaultdict(lambda: defaultdict(list))
    for cname in class_names:
        group_name = next(group for group, members in args.class_groups_raw.items() if cname in members)
        group_id = args.class_groups_id[group_name]

        print(f"\n[K={args.K}] [Fold={args.fold_idx}] [eval] class={cname}")
        class_id = name_to_idx[cname]
        allowed_strict = [class_id]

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
            group_gts_by_image[group_name][img_id] = gt_xyxy

            npz_file = img_path.with_suffix(".npz")

            if npz_file.exists():
                data = np.load(npz_file)
                boxes = data["boxes"]
                embs = data["embs"]
            else:
                print(f'{npz_file.name} embedding extracting.')
                boxes, embs = run_detector_with_tiling(img, args.min_area, args.device, do_tiles)
                np.savez(npz_file, boxes=boxes, embs=embs)

            if len(embs) == 0:
                # still count image/gt
                for row in (strict_rows[cname], relaxed_rows[cname]):
                    row["images"] += 1
                    row["total_gt"] += len(gt_xyxy)

                print(f"[K={args.K}] [{cname}/{img_path.name}] props=0")
                continue

            # cosine to all prototypes
            E = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
            # if args.proto == 'topk_avg':
            #     Pmat = P
            # else:
            #     Pmat = class_protos[cname]

            Pmat = class_protos[cname]
            PmatG = group_protos[group_name]

            S = cosine_mat(E, Pmat)  # [N,C]
            S_G = cosine_mat(E, PmatG)  # [N,C]

            # # -- STRICT --
            # if args.proto == 'topk_avg':
            #     s_strict, _ = mask_scores(S, allowed_strict)
            # else:
            #     s_strict = np.max(S, axis=1)

            if len(np.shape(S)) == 1:
                s_strict = S
                s_strict_G = S_G
            else:
                s_strict = np.max(S, axis=1)
                s_strict_G = np.max(S_G, axis=1)

            ### ----------------- refine prediction uses Binary Classifier --------------
            if args.binary_classifier:
                cnn_dir = args.cnn_dir / cname / args.inter_dir
                classifier, tf_eval, crop_size, ctx = load_cnn_for_class(cnn_dir, cname, args.device)

                xb = crops_to_tensor(img, boxes, tf_eval, context=ctx).to(args.device, non_blocking=True)
                # xb = crops_to_tensor(img, boxes, tf_eval, args.device, context=ctx).to(args.device, non_blocking=True)
                logits = classifier(xb).squeeze(-1)
                prob_owl = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)

                mask_true = prob_owl >= float(args.thr_use)
                mask_false = ~mask_true

                boxes, s_strict = boxes[mask_true], s_strict[mask_true]
                boxes_false, s_strict_false = boxes[mask_false], s_strict[mask_false]

            ### ---------- VISUALIZE_modified by Gyue (STRICT) ----------
            if args.visualization:
                visualize_result(args, img_path, cname, img, gt_xyxy, s_strict, boxes)

            group_cand[img_id][group_name].append((boxes, s_strict, gt_xyxy))

            ### ------------- Evaluate Candidate Predictions For single-point metrics (τ + NMS + TOP_K)
            keep_tau = np.where(s_strict >= args.tau)[0]
            keep_tau_G = np.where(s_strict_G >= args.tau)[0]
            pb, ps = (
                boxes[keep_tau], s_strict[keep_tau]) \
                if keep_tau.size > 0 else (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))

            pb_G, ps_G = (
                boxes[keep_tau_G], s_strict_G[keep_tau_G]) \
                if keep_tau_G.size > 0 else (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))

            if len(pb) > 0:
                kept = nms_xyxy(pb, ps, args.nms_iou)
                pb, ps = pb[kept], ps[kept]
                if args.top_k and len(ps) > args.top_k:
                    topk = ps.argsort()[::-1][:args.top_k]
                    pb, ps = pb[topk], ps[topk]

            tp, fp, fn, cov = match_and_score(pb, ps, gt_xyxy, args.ap_iou)

            R = strict_rows[cname]
            R["TP"] += tp
            R["FP"] += fp
            R["FN"] += fn
            R["covered"] += cov
            R["total_gt"] += len(gt_xyxy)
            R["images"] += 1
            R["fp_count"] += fp

            if len(pb_G) > 0:
                kept_G = nms_xyxy(pb_G, ps_G, args.nms_iou)
                pb_G, ps_G = pb_G[kept_G], ps_G[kept_G]
                if args.top_k and len(ps_G) > args.top_k:
                    topk_G = ps_G.argsort()[::-1][:args.top_k]
                    pb_G, ps_G = pb_G[topk_G], ps_G[topk_G]

            tp, fp, fn, cov = match_and_score(pb_G, ps_G, gt_xyxy, args.ap_iou)

            G = group_rows[group_name]
            G["TP"] += tp
            G["FP"] += fp
            G["FN"] += fn
            G["covered"] += cov
            G["total_gt"] += len(gt_xyxy)
            G["images"] += 1
            G["fp_count"] += fp

            # For AP: use ALL predictions after NMS (no τ filter, no TOP_K)
            if len(boxes) > 0:
                kept_all = nms_xyxy(boxes, s_strict, args.nms_iou) if len(boxes) > 0 else []
                if kept_all:
                    b_all = boxes[kept_all]
                    s_all = s_strict[kept_all]
                    for b_, s_ in zip(b_all, s_all):
                        ap_pred_strict[cname].append((img_id, float(s_), b_.astype(np.float32)))
                        ap_pred_group[group_name].append((img_id, float(s_), b_.astype(np.float32)))

    # -------- Evaluate Candidate Predictions after postprocessing for group_post ------------
    for tmp_img_id, group_dict in group_cand.items():
        for tmp_g_name, cand_list in group_dict.items():
            tmp_boxes_filtered = []
            tmp_strict_filtered = []
            for tmp_cand_list in cand_list:
                keep_tau = np.where(tmp_cand_list[1] >= args.tau)[0]
                tmp_pb, tmp_ps = (
                    tmp_cand_list[0][keep_tau], tmp_cand_list[1][keep_tau]) \
                    if keep_tau.size > 0 else (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))

                tmp_boxes_filtered.append(tmp_pb)
                tmp_strict_filtered.append(tmp_ps)

            tmp_boxes_filtered = np.concatenate(tmp_boxes_filtered, axis=0)
            tmp_strict_filtered = np.concatenate(tmp_strict_filtered, axis=0)
            tmp_boxes = np.concatenate([x[0] for x in cand_list], axis=0)
            tmp_strict = np.concatenate([x[1] for x in cand_list], axis=0)
            tmp_gt_xyxx = cand_list[0][2]

            # For single-point metrics (τ + NMS + TOP_K)
            if len(tmp_boxes_filtered) > 0:
                kept = nms_xyxy(tmp_boxes_filtered, tmp_strict_filtered, args.nms_iou)
                tmp_boxes_filtered, tmp_strict_filtered = tmp_boxes_filtered[kept], tmp_strict_filtered[kept]
                if args.top_k and len(tmp_strict_filtered) > args.top_k:
                    topk = tmp_strict_filtered.argsort()[::-1][:args.top_k]
                    tmp_boxes_filtered, tmp_strict_filtered = tmp_boxes_filtered[topk], tmp_strict_filtered[topk]

            tp, fp, fn, cov = match_and_score(tmp_boxes_filtered, tmp_strict_filtered, tmp_gt_xyxx, args.ap_iou)

            G_post = group_post_rows[tmp_g_name]
            G_post["TP"] += tp
            G_post["FP"] += fp
            G_post["FN"] += fn
            G_post["covered"] += cov
            G_post["total_gt"] += len(tmp_gt_xyxx)
            G_post["images"] += 1
            G_post["fp_count"] += fp

            # For AP: use ALL predictions after NMS (no τ filter, no TOP_K)
            if len(tmp_boxes) > 0:
                kept_all = nms_xyxy(tmp_boxes, tmp_strict, args.nms_iou) if len(tmp_boxes) > 0 else []
                if kept_all:
                    b_all = tmp_boxes[kept_all]
                    s_all = tmp_strict[kept_all]
                    for b_, s_ in zip(b_all, s_all):
                        ap_pred_group_post[tmp_g_name].append((tmp_img_id, float(s_), b_.astype(np.float32)))

    # ----- Compute AP@0.5 per class (STRICT/RELAXED) -----
    for g_name_tmp, ap_pred_group_tmp in ap_pred_group.items():
        g_tot_ap_result[g_name_tmp] = compute_ap50(ap_pred_group_tmp, group_gts_by_image[g_name_tmp], args.ap_iou)

    for g_name_tmp, ap_pred_group_post_tmp in ap_pred_group_post.items():
        g_post_tot_ap_result[g_name_tmp] = compute_ap50(ap_pred_group_post_tmp, group_gts_by_image[g_name_tmp], args.ap_iou)

    for c_name_tmp, ap_pred_strict_tmp in ap_pred_strict.items():
        tot_ap_result[c_name_tmp] = compute_ap50(ap_pred_strict_tmp, gts_by_image[c_name_tmp], args.ap_iou)

    write_csv_tot(
        "STRICT",
        strict_rows, tot_ap_result,
        group_rows, g_tot_ap_result,
        group_post_rows, g_post_tot_ap_result,
        class_names, groups_name,
        args)


if __name__ == "__main__":
    # ========= Config =========
    OUT_IDX = Path("../index").resolve()
    VIZ_DIR = Path("../results/viz_fixed_5").resolve()  # visualizations (now grouped by k<K>)
    METRICS_DIR = Path("../results/metrics_fixed_5").resolve() # per-class CSVs (grouped by k<K>)
    CNN_DIR = Path("../cnn_models_roi_on_fly").resolve()

    parser = argparse.ArgumentParser()
    parser.add_argument('-seed', "--seed", type=int, default=42)
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-t', "--tau", type=float, default=0.95,
                        help="cosine similarity threshold to prototype")
    parser.add_argument("--K", type=int, default=2)
    parser.add_argument("--fold_idx", type=int, default=5)
    parser.add_argument('-tk', "--top_k", type=int, default=15)
    parser.add_argument('-ma', "--min_area", type=float, default=0.0)
    parser.add_argument('-nt', "--nms_iou", type=float, default=0.10,
                        help="NMS IoU for both metrics and viz")
    parser.add_argument('-ai', "--ap_iou", type=float, default=0.30,
                        help="IoU threshold for TP/FN (coverage@0.5 in your headers originally")
    parser.add_argument('-p', "--proto", type=str, default='topk_avg',
                        help="['topk_avg', 'topk_raw', 'topk_cluster']")
    parser.add_argument('-bc', "--binary_classifier", action='store_true')
    parser.add_argument('-bct', "--thr_use", type=float, default=0.50)

    parser.add_argument('-nc', "--num_clusters", type=int, default=4)
    parser.add_argument('-sample', "--eval_sample", action='store_true')
    parser.add_argument('-fcv', "--fold_cv", action='store_true')
    parser.add_argument('-vis', "--visualization", action='store_true')
    args = parser.parse_args()

    # Directory for class embeddings
    args.out_idx = OUT_IDX # where pos_<class>.pt live
    args.cnn_dir = CNN_DIR

    # Directory for evaluation result
    args.vis_dir = VIZ_DIR
    args.metric_dir = METRICS_DIR

    args.class_groups_raw = CLASS_GROUPS_RAW
    args.class_groups_id = CLASS_GROUPS_ID

    # args.eval_sample = True
    # args.fold_cv = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prototype setting: take top-K IoU embeddings **per GT** from the TRAIN (80%) images
    PROTO_TOP_PER_GT: Union[int, List[int]] = [1, 2, 3, 4, 5]
    Ks: Iterable[int] = PROTO_TOP_PER_GT if isinstance(PROTO_TOP_PER_GT, (list, tuple)) else [int(PROTO_TOP_PER_GT)]

    print(f"Load Class Embedding Vectors\n")
    packs = load_pos_packs(args.out_idx)

    splits = create_5fold_splits(packs, args.seed)

    # Build per-class splits (80/20) once
    if args.fold_cv:
        print(f"Data split for 5-fold cross validation\n")
        for fold_idx, split in splits.items():
            args.inter_dir = f"{args.seed}_fold_{fold_idx}"
            for k in Ks:
                print(f"Evaluation for {args.proto}_K_{k}_fold: {fold_idx}")
                args.K = k
                args.fold_idx = fold_idx
                run(args, split)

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
        fold_idx = 0
        split = splits[fold_idx]
        args.inter_dir = f"{args.seed}_fold_{fold_idx}"
        for k in Ks:
            print(f"Evaluation for {args.proto}_K_{k}_fold: {fold_idx}")
            args.K = k
            args.fold_idx = fold_idx
            run(args, split)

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




