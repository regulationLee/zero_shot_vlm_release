#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Mining v2 (pre-label NMS disabled):
- TRUE  (right.pt):        IoU >= 0.50  w.r.t. any GT in the image (keep ALL; no top-k)
- HARD WRONG (hard_wrong.pt): 0.10 <= IoU < 0.50 (keep ALL)
- OTHER WRONG (wrong.pt):  cosine(img_proto) >= 0.80 AND IoU < 0.10 AND not TRUE
    where img_proto = mean of L2-normalized embeddings of TRUE proposals in the same image.
Notes:
- No pre-label NMS: we keep every proposal and label it; more data > less data.
- Saved fields per pile: embeddings, boxes_xyxy_norm, cosine_to_img_proto (NaN if not applicable),
  ious_to_best_gt, meta (image_path, gt info, proposal_idx, from_tile, W, H, source).
"""

import os
import sys
import random
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import Owlv2Processor, Owlv2ForObjectDetection

from utils.infer_utils import *

# ========= Config =========
SRC_ROOT = Path("/home/dromii_shared/obstacle_subclass").resolve()
# SRC_ROOT = Path("../dataset/sample_data").resolve() # dataset: class/{images,labels}
PILES_DIR = Path("../crop_dataset").resolve()  # output piles: right.pt, hard_wrong.pt, wrong.pt
MODEL_NAME = "google/owlv2-large-patch14-ensemble"

# Mining thresholds
IOU_TRUE = 0.50  # TRUE (positives) threshold
HARD_L = 0.10  # lower bound for HARD WRONG (inclusive)
HARD_U = 0.50  # upper bound for HARD WRONG (exclusive)
TAU_IMG = 0.80  # per-image prototype cosine threshold for OTHER WRONG

# Pre-label dedup — DISABLED (we want more data)
# (kept here as a switch for clarity; but code path is removed)
NMS_IOU = 0.0  # 0.0 => disabled (no pre-label NMS)

# Tiling (same as before)
PATCH, OVERLAP = 1008, 500
STRIDE, CORE = PATCH - OVERLAP, 250
TILE_EXCEPT = {"group_of_trees"}  # case-insensitive

# # Repro
# RANDOM_SEED = 42
# random.seed(RANDOM_SEED)
# np.random.seed(RANDOM_SEED)
# torch.manual_seed(RANDOM_SEED)


# ========= Utils =========
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def l2norm_t(x: torch.Tensor, dim=-1, eps=1e-8):
    return x / x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps)


def boxes_cxcywh_to_xyxy_norm(a: np.ndarray) -> np.ndarray:
    c = a[:, 0];
    d = a[:, 1];
    w = a[:, 2];
    h = a[:, 3]
    return np.stack([c - w / 2, d - h / 2, c + w / 2, d + h / 2], axis=1).astype(np.float32)


def iou_xyxy(A, B):
    if A.size == 0 or B.size == 0: return np.zeros((A.shape[0], B.shape[0]), np.float32)
    a = A[:, None, :];
    b = B[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0]);
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2]);
    iy2 = np.minimum(a[..., 3], b[..., 3])
    iw = np.clip(ix2 - ix1, 0, None);
    ih = np.clip(iy2 - iy1, 0, None);
    inter = iw * ih
    ua = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (
                b[..., 3] - b[..., 1]) - inter + 1e-8
    return (inter / ua).astype(np.float32)


def read_gt_yolo(txt: Path) -> np.ndarray:
    if not txt.exists(): return np.zeros((0, 5), np.float32)
    out = []
    for ln in txt.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if len(p) < 5: continue
        try:
            cid = int(float(p[0]));
            cx, cy, w, h = map(float, p[1:5]);
            out.append((cid, cx, cy, w, h))
        except:
            pass
    return np.array(out, np.float32) if out else np.zeros((0, 5), np.float32)


def load_image(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path).convert("RGB"))


# ========= OWLv2 =========
@torch.no_grad()
def infer_boxes_and_embs(img: Image.Image, DEVICE) -> Tuple[np.ndarray, np.ndarray]:
    # DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proc = Owlv2Processor.from_pretrained(MODEL_NAME)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL_NAME).to(DEVICE).eval()
    """
    Returns:
      boxes [N,4] xyxy norm
      embs  [N,768] L2-normalized
    """
    inp = proc(images=img, return_tensors="pt").to(DEVICE)
    fmap = model.image_embedder(inp.pixel_values)[0]  # [1,h,w,D]
    _, h, w, D = fmap.shape
    feats = fmap.reshape(1, h * w, D)
    pred = model.box_predictor(feats, feature_map=fmap)[0].detach().cpu().numpy()  # [N,4] cxcywh norm
    _, cls = model.class_predictor(feats)  # [1,N,768]
    boxes = np.clip(boxes_cxcywh_to_xyxy_norm(pred), 0.0, 1.0)
    embs = l2norm_t(cls[0].float(), dim=-1).cpu().numpy().astype(np.float32)  # [N,768]
    return boxes, embs


@torch.no_grad()
def run_detector_with_tiling(img: Image.Image, DEVICE, do_tiles: bool):
    """Aggregate proposals from full image + tiles. Also track tile-origin flag."""
    W, H = img.size
    all_boxes = []
    all_embs = []
    all_from_tile = []
    # full
    b, e = infer_boxes_and_embs(img, DEVICE)
    all_boxes.append(b)
    all_embs.append(e)
    all_from_tile.append(np.zeros((b.shape[0],), dtype=bool))
    # tiles
    if do_tiles:
        xs = list(range(0, max(W - PATCH, 0) + 1, STRIDE))
        ys = list(range(0, max(H - PATCH, 0) + 1, STRIDE))
        if W > PATCH and xs[-1] != W - PATCH: xs.append(W - PATCH)
        if H > PATCH and ys[-1] != H - PATCH: ys.append(H - PATCH)
        if W <= PATCH: xs = [0]
        if H <= PATCH: ys = [0]
        for y0 in ys:
            for x0 in xs:
                tile = img.crop((x0, y0, x0 + PATCH, y0 + PATCH))
                tb, te = infer_boxes_and_embs(tile, DEVICE)
                if tb.shape[0] == 0: continue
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
                    all_from_tile.append(np.ones((gb.shape[0],), dtype=bool))
    if len(all_boxes) == 0:
        return (np.zeros((0, 4), np.float32), np.zeros((0, 768), np.float32), np.zeros((0,), dtype=bool))
    B = np.concatenate(all_boxes, 0)
    E = np.concatenate(all_embs, 0)
    F = np.concatenate(all_from_tile, 0)
    return B, E, F


# ========= Pile helpers =========
def init_pile_acc():
    return {"embeddings": [], "boxes_xyxy_norm": [], "cosine_to_img_proto": [], "ious_to_best_gt": [], "meta": []}


def extend_pile(pile, emb, box, cos_img, iou, meta):
    pile["embeddings"].append(emb.astype(np.float32))
    pile["boxes_xyxy_norm"].append(box.astype(np.float32))
    pile["cosine_to_img_proto"].append(float(cos_img) if cos_img is not None else float("nan"))
    pile["ious_to_best_gt"].append(float(iou))
    pile["meta"].append(meta)


def finalize_and_save_pile(pile, out_path: Path, cname: str):
    if len(pile["embeddings"]) == 0:
        obj = {"class": cname,
               "embeddings": torch.zeros((0, 768), dtype=torch.float32),
               "boxes_xyxy_norm": np.zeros((0, 4), np.float32),
               "cosine_to_img_proto": np.zeros((0,), np.float32),
               "ious_to_best_gt": np.zeros((0,), np.float32),
               "meta": []}
        ensure_dir(out_path.parent)
        torch.save(obj, out_path)
        print(f"[save-empty] {out_path}")
        return
    E = torch.from_numpy(np.stack(pile["embeddings"], 0))
    B = np.stack(pile["boxes_xyxy_norm"], 0)
    C = np.array(pile["cosine_to_img_proto"], dtype=np.float32)
    I = np.array(pile["ious_to_best_gt"], dtype=np.float32)
    obj = {"class": cname, "embeddings": E, "boxes_xyxy_norm": B,
           "cosine_to_img_proto": C, "ious_to_best_gt": I, "meta": pile["meta"]}
    ensure_dir(out_path.parent)
    torch.save(obj, out_path)
    print(f"[saved] {out_path}  (N={E.shape[0]})")

def get_img_path(cname):
    img_dir = SRC_ROOT / cname / "images"
    # img_dir = SRC_ROOT / "images"

    # gather ALL images (no split)
    all_imgs: List[Path] = []
    for ext in ("*.jpg", "*.JPG", "*.png", "*.PNG", "*.jpeg", "*.JPEG", "*.tif", "*.tiff"):
        all_imgs += list(img_dir.glob(ext))
    all_imgs = sorted(all_imgs)
    return all_imgs


# ========= Mining per class =========
def mine_class(cname: str, all_imgs = None, DEVICE="0"):
    print(f"\n[mine] class={cname}")

    if all_imgs is None:
        all_imgs = get_img_path(cname)
    else:
        all_imgs = {Path(p) for p in all_imgs}
        all_imgs = sorted(all_imgs)

    lbl_dir = SRC_ROOT / cname / "labels"
    do_tiles = (cname.lower() not in {s.lower() for s in TILE_EXCEPT})
    piles = {"right": init_pile_acc(), "hard_wrong": init_pile_acc(), "wrong": init_pile_acc()}

    if not all_imgs:
        print(f"[warn] no images for class {cname}")
        return piles

    for img_path in all_imgs:
        img = load_image(img_path)
        W, H = img.size
        gt = read_gt_yolo(lbl_dir / f"{img_path.stem}.txt")
        gt_xyxy = boxes_cxcywh_to_xyxy_norm(gt[:, 1:5]) if gt.shape[0] else np.zeros((0, 4), np.float32)

        boxes, embs, from_tile = run_detector_with_tiling(img, DEVICE, do_tiles=do_tiles)
        if len(embs) == 0:
            print(f"[{cname}/{img_path.name}] props=0")
            continue

        # ---- NO pre-label NMS (keep everything) ----

        # IoU to GT
        if gt_xyxy.shape[0] > 0:
            ious = iou_xyxy(boxes, gt_xyxy)  # [M, G]
            best_gt = ious.argmax(axis=1)  # [M]
            best_iou = ious.max(axis=1)  # [M]
        else:
            best_gt = np.full((len(boxes),), -1, dtype=np.int32)
            best_iou = np.zeros((len(boxes),), dtype=np.float32)

        # ------- TRUE (IoU >= 0.5): keep ALL -------
        mask_true = best_iou >= IOU_TRUE
        true_idx = np.where(mask_true)[0]

        # Build per-image prototype from TRUE embeddings (if any)
        if true_idx.size > 0:
            E_true = embs[true_idx]
            E_true = E_true / (np.linalg.norm(E_true, axis=1, keepdims=True) + 1e-12)
            img_proto = E_true.mean(axis=0)
            img_proto = img_proto / (np.linalg.norm(img_proto) + 1e-12)
        else:
            img_proto = None

        # ------- HARD WRONG (0.10 <= IoU < 0.50) -------
        mask_hard = (best_iou >= HARD_L) & (best_iou < HARD_U)
        hard_idx = np.where(mask_hard)[0]

        # ------- OTHER WRONG (cos >= 0.80 to per-image proto AND IoU < 0.10) -------
        if img_proto is not None:
            E_all = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
            cos_img = (E_all @ img_proto.reshape(-1, 1)).reshape(-1)
        else:
            cos_img = np.full((len(embs),), np.nan, dtype=np.float32)

        mask_not_true = best_iou < IOU_TRUE
        mask_easy_band = best_iou < HARD_L  # IoU < 0.10
        mask_other = mask_not_true & mask_easy_band
        if img_proto is not None:
            mask_other = mask_other & (cos_img >= TAU_IMG)
        other_idx = np.where(mask_other)[0]

        # -------- Save TRUE --------
        for j in true_idx:
            meta = {"image_path": str(img_path), "split": "all", "class": cname,
                    "matched_gt_idx": int(best_gt[j]),
                    "gt_box_xyxy_norm": gt_xyxy[int(best_gt[j])].astype(np.float32).tolist() if gt_xyxy.size else None,
                    "proposal_idx": int(j), "from_tile": bool(from_tile[j]),
                    "W": int(W), "H": int(H), "source": "harvest"}
            extend_pile(piles["right"], embs[j], boxes[j],
                        cos_img[j] if img_proto is not None else None,
                        float(best_iou[j]), meta)

        # -------- Save HARD WRONG --------
        for j in hard_idx:
            meta = {"image_path": str(img_path), "split": "all", "class": cname,
                    "matched_gt_idx": int(best_gt[j]),
                    "gt_box_xyxy_norm": gt_xyxy[int(best_gt[j])].astype(np.float32).tolist() if gt_xyxy.size else None,
                    "proposal_idx": int(j), "from_tile": bool(from_tile[j]),
                    "W": int(W), "H": int(H), "source": "harvest"}

            extend_pile(piles["hard_wrong"], embs[j], boxes[j],
                        cos_img[j] if img_proto is not None else None,
                        float(best_iou[j]), meta)

        # -------- Save OTHER WRONG --------
        for j in other_idx:
            meta = {"image_path": str(img_path), "split": "all", "class": cname,
                    "matched_gt_idx": -1,
                    "gt_box_xyxy_norm": None,
                    "proposal_idx": int(j), "from_tile": bool(from_tile[j]),
                    "W": int(W), "H": int(H), "source": "harvest_cos_img"}
            extend_pile(piles["wrong"], embs[j], boxes[j],
                        cos_img[j] if img_proto is not None else None,
                        float(best_iou[j]), meta)

        print(f"[{cname}/{img_path.name}] props={len(embs)}  "
              f"true+={len(true_idx)}  hard_wrong+={len(hard_idx)}  other_wrong+={len(other_idx)}")

    return piles


# ========= Orchestrate =========
def generate_crop_dataset(splits, DEVICE):
    ensure_dir(PILES_DIR)

    # discover classes by folder names that contain images/
    classes = [p.name for p in sorted(SRC_ROOT.iterdir()) if (p / "images").exists()]
    print("Classes:", classes)

    for cname in classes:
        for fold_idx, split in splits.items():
            all_images = split[fold_idx][class_label]

            piles = mine_class(cname, all_images, DEVICE)
            base = PILES_DIR / cname
            finalize_and_save_pile(piles["right"], base / f"{seed}_fold_{fold_idx}" / "right.pt", cname)
            finalize_and_save_pile(piles["hard_wrong"], base / f"{seed}_fold_{fold_idx}" / "hard_wrong.pt", cname)
            finalize_and_save_pile(piles["wrong"], base / f"{seed}_fold_{fold_idx}" / "wrong.pt", cname)

    print("\nDone. Per-class piles saved under 'crop_dataset/<class>/{right,hard_wrong,wrong}.pt'.")


if __name__ == "__main__":
    OUT_IDX = Path("../index").resolve()

    device_id = sys.argv[1] if sys.argv[1] != "-" else "0"
    class_label = sys.argv[2] if sys.argv[2] != "-" else None
    seed = int(sys.argv[3]) if sys.argv[3] != "-" else 42

    # device_id = "0"
    # class_label = "Headstone_without_Mound"
    # seed = 42

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = device_id
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    packs = load_pos_packs(OUT_IDX)
    splits = create_5fold_splits(packs, seed)

    if class_label is not None:
        print("Class:", class_label)

        for fold_idx, split in splits.items():
            all_images = split[class_label][0]

            piles = mine_class(class_label, all_images, DEVICE)
            base = PILES_DIR / class_label
            finalize_and_save_pile(piles["right"], base / f"{seed}_fold_{fold_idx}" / "right.pt", class_label)
            finalize_and_save_pile(piles["hard_wrong"], base / f"{seed}_fold_{fold_idx}" / "hard_wrong.pt", class_label)
            finalize_and_save_pile(piles["wrong"], base / f"{seed}_fold_{fold_idx}" / "wrong.pt", class_label)

        print(f"\nDone. {class_label} crop dataset saved under 'crop_dataset/{class_label}/right,hard_wrong,wrong.pt'.")
    else:
        generate_crop_dataset(splits, DEVICE)
