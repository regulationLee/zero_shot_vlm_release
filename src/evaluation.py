########## Define variables and hyperpararmeters ##########

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, csv, random
from pathlib import Path
from typing import Dict, List, Tuple, Any, Iterable, Union
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import torch
from transformers import Owlv2Processor, Owlv2ForObjectDetection

# ========= Config =========
SRC_ROOT   = Path("/home/dromii_shared/obstacle_subclass").resolve()   # dataset: class/{images,labels}
OUT_IDX    = Path("index").resolve()                                   # where pos_<class>.pt live
VIZ_DIR    = Path("viz_fixed_5").resolve()                             # visualizations (now grouped by k<K>)
METRICS_DIR= Path("metrics_fixed_5").resolve()                         # per-class CSVs (grouped by k<K>)
MODEL_NAME = "google/owlv2-large-patch14-ensemble"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

# Groups for RELAXED evaluation (names must match your pos_*.pt 'class' fields)
CLASS_GROUPS_RAW: Dict[str, List[str]] = {
    "building":   ["house", "factory", "shed"],
    "vegetation": ["single_tree", "group_of_trees"],
    "burial":     ["Mound_with_Headstone", "Headstone_without_Mound"],
    "polytunnel": ["polytunnel_with_cover", "polytunnel_no_cover"],
    "field":      ["with_crop", "without_crop"],
}

# Prototype setting: take top-K IoU embeddings **per GT** from the TRAIN (80%) images
# CHANGED: only check top 2, 3, 4.
PROTO_TOP_PER_GT: Union[int, List[int]] = [2, 3, 4]

# Repro
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


########## Define utility functions ##########

# ========= Utils =========
def l2norm_t(x: torch.Tensor, dim=-1, eps=1e-8):
    return x / x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps)


def cosine_mat(E: np.ndarray, P: np.ndarray) -> np.ndarray:
    """E: [N,D], P: [C,D] (both L2) -> [N,C] cosine"""
    return (E @ P.T).astype(np.float32)


def boxes_cxcywh_to_xyxy_norm(a: np.ndarray) -> np.ndarray:
    c = a[:, 0]
    d = a[:, 1]
    w = a[:, 2]
    h = a[:, 3]
    return np.stack([c - w / 2, d - h / 2, c + w / 2, d + h / 2], axis=1).astype(np.float32)


def iou_xyxy(A, B):
    if A.size == 0 or B.size == 0:
        return np.zeros((A.shape[0], B.shape[0]), np.float32)

    a = A[:, None, :];
    b = B[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])

    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih

    ua = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (
                b[..., 3] - b[..., 1]) - inter + 1e-8
    return (inter / ua).astype(np.float32)


def nms_xyxy(boxes, scores, iou_thr):
    if len(boxes) == 0: return []
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break

        ious = iou_xyxy(boxes[i:i + 1], boxes[rest]).reshape(-1)
        rest = rest[ious <= iou_thr]
        order = rest
    return keep


def read_gt_yolo(txt: Path) -> np.ndarray:
    if not txt.exists():
        return np.zeros((0, 5), np.float32)

    out = []
    for ln in txt.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if len(p) < 5:
            continue

        try:
            cid = int(float(p[0]))
            cx, cy, w, h = map(float, p[1:5])
            out.append((cid, cx, cy, w, h))
        except:
            pass
    return np.array(out, np.float32) if out else np.zeros((0, 5), np.float32)


def load_image(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path).convert("RGB"))


def canonical(s: str) -> str:
    return s.strip().lower()


########## Calling Owlv2 model and inference function ##########

# ========= Model =========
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


# ========= Packs / Splits / Prototypes =========
def load_pos_packs(idx_dir: Path):
    packs = {}
    for p in sorted(idx_dir.glob("pos_*.pt")):
        obj = torch.load(p, map_location="cpu")
        cname = obj.get("class", p.stem.replace("pos_", ""))
        packs[cname] = obj

    if not packs:
        raise RuntimeError(f"No pos_*.pt found in {idx_dir}")

    return packs


def split_80_20(imgs: List[str]) -> Tuple[set, set]:
    shuffled = list(imgs)
    random.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * 0.80))
    return set(shuffled[:n_train]), set(shuffled[n_train:])


def build_class_protos_topk(
        packs: Dict[str, dict],
        K: int,
        splits: Dict[str, Tuple[set, set]],
) -> Dict[str, np.ndarray]:
    """
    For each class, build a prototype by taking top-K IoU embeddings **per GT**
    from TRAIN images only (80%). Fallbacks to mean of all train embs if meta is missing.
    """
    protos = {}
    for cname, obj in packs.items():
        embs: torch.Tensor = obj["embeddings"].float()
        meta: List[dict] = obj.get("metadata", [])
        if embs.numel() == 0 or not meta:
            # fallback: mean of all embs (L2->mean->L2)
            e = l2norm_t(embs, dim=-1).cpu().numpy().astype(np.float32)
            if e.size == 0:
                print(f"[proto/K={K}] {cname}: no embeddings; skipping.")
                continue
            p = e.mean(axis=0);
            p /= (np.linalg.norm(p) + 1e-12)
            protos[cname] = p.astype(np.float32)
            print(f"[proto/K={K}] {cname}: fallback mean over ALL ({len(e)})")
            continue

        train_set, _ = splits[cname]
        # index entries that are in TRAIN images
        idx_train = [i for i, m in enumerate(meta) if m.get("image_path") in train_set]
        if not idx_train:
            # fallback: mean of all embs
            e = l2norm_t(embs, dim=-1).cpu().numpy().astype(np.float32)
            p = e.mean(axis=0);
            p /= (np.linalg.norm(p) + 1e-12)
            protos[cname] = p.astype(np.float32)
            print(f"[proto/K={K}] {cname}: no train embs; fallback ALL ({len(e)})")
            continue

        # group by (image, gt_id) and pick top-K by IoU per group
        per_group: Dict[Tuple[str, int], List[Tuple[int, float]]] = {}
        for i in idx_train:
            m = meta[i]
            imgp = m.get("image_path", "")
            gid = int(m.get("gt_id", -1))
            iou = float(m.get("iou", 0.0))
            per_group.setdefault((imgp, gid), []).append((i, iou))

        selected: List[int] = []
        for key, lst in per_group.items():
            lst.sort(key=lambda t: t[1], reverse=True)
            take = lst[:max(1, K)]
            selected.extend([i for (i, _) in take])

        if not selected:
            # final fallback on TRAIN subset
            selected = idx_train[:max(1, K)]

        E = embs.index_select(0, torch.tensor(selected, dtype=torch.long))
        e = l2norm_t(E, dim=-1).cpu().numpy().astype(np.float32)
        p = e.mean(axis=0);
        p /= (np.linalg.norm(p) + 1e-12)
        protos[cname] = p.astype(np.float32)
        print(f"[proto/K={K}] {cname}: train_imgs={len(train_set)}  groups={len(per_group)}  used_embs={len(selected)}")
    return protos


def split_per_class_80_20(packs: Dict[str, dict]) -> Dict[str, Tuple[set, set]]:
    splits = {}
    for cname, obj in packs.items():
        meta: List[dict] = obj.get("metadata", [])
        images = sorted({m["image_path"] for m in meta})
        train, test = split_80_20(images)
        splits[cname] = (train, test)
        print(f"[split] {cname}: {len(train)}/{len(images)} train (80%)")
    return splits


def resolve_groups(packs, class_groups_raw):
    def canonical(s: str) -> str:
        return s.strip().lower()

    name_map = {canonical(k): k for k in packs.keys()}
    groups_resolved = {}
    print("\n[debug] Available classes:", ", ".join(sorted(packs.keys())))
    for gname, members in class_groups_raw.items():
        ok, miss = [], []
        for m in members:
            cm = canonical(m)
            if cm in name_map:
                ok.append(name_map[cm])
            else:
                aliases = {"tree": "single_tree", "group-of-trees": "group_of_trees"}
                if cm in aliases and aliases[cm] in name_map:
                    ok.append(name_map[aliases[cm]])
                else:
                    miss.append(m)
        if ok: groups_resolved[gname] = sorted(list(set(ok)))
        print(f"[groups] {gname}: members={ok if ok else []}  missing={miss if miss else []}")
    return groups_resolved


# ========= Metrics helpers =========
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


# ========= Evaluation (STRICT vs RELAXED at fixed τ), per K =========
def evaluate_and_visualize_for_k(packs: Dict[str, dict], K: int):
    base_viz = VIZ_DIR / f"k{K}"
    base_metrics = METRICS_DIR / f"k{K}"
    ensure_dirs(base_viz, base_metrics)

    # Build per-class splits (80/20) once
    splits = split_per_class_80_20(packs)

    # Build per-class prototypes from TRAIN(80%) using top-K per-GT
    class_protos = build_class_protos_topk(packs, K=K, splits=splits)
    class_names = sorted(class_protos.keys())
    if not class_names:
        print(f"[K={K}] No classes with prototypes found.")
        return

    P = np.stack([class_protos[c] for c in class_names], 0)  # [C,D] (L2)
    name_to_idx = {c: i for i, c in enumerate(class_names)}

    # Build groups (RELAXED) as indices over class_names
    groups_resolved = resolve_groups(packs, CLASS_GROUPS_RAW)
    group_to_member_ix = {
        g: [name_to_idx[c] for c in members if c in name_to_idx]
        for g, members in groups_resolved.items()
    }

    # class -> union of group members it belongs to
    from collections import defaultdict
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

    # ===== MAIN LOOP =====
    for cname in class_names:
        print(f"\n[K={K}] [eval] class={cname}")
        class_id = name_to_idx[cname]
        allowed_strict = [class_id]
        allowed_relaxed = class_to_relaxed_members.get(class_id, [class_id])

        obj = packs[cname]
        train_imgs, test_imgs = splits[cname]

        img_dir = SRC_ROOT / cname / "images"
        lbl_dir = SRC_ROOT / cname / "labels"
        do_tiles = (cname.lower() not in {s.lower() for s in TILE_EXCEPT})

        # collect unseen images (20% TEST)
        unseen = []
        for ext in ("*.jpg", "*.JPG", "*.png", "*.PNG", "*.jpeg", "*.JPEG", "*.tif", "*.tiff"):
            unseen += [p for p in img_dir.glob(ext) if str(p) in test_imgs]

        unseen = sorted(unseen)
        (base_viz / "STRICT" / cname).mkdir(parents=True, exist_ok=True)
        (base_viz / "RELAXED" / cname).mkdir(parents=True, exist_ok=True)

        for img_path in unseen:
            img_id = img_path.name
            img = load_image(img_path)
            gt = read_gt_yolo(lbl_dir / f"{img_path.stem}.txt")
            gt_xyxy = boxes_cxcywh_to_xyxy_norm(gt[:, 1:5]) if gt.shape[0] else np.zeros((0, 4), np.float32)
            gts_by_image[cname][img_id] = gt_xyxy

            boxes, embs = run_detector_with_tiling(img, do_tiles)
            if len(embs) == 0:
                # still count image/gt
                for row in (strict_rows[cname], relaxed_rows[cname]):
                    row["images"] += 1
                    row["total_gt"] += len(gt_xyxy)

                print(f"[K={K}] [{cname}/{img_path.name}] props=0")
                continue

            # cosine to all prototypes
            E = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
            Pmat = P
            S = cosine_mat(E, Pmat)  # [N,C]

            # -- STRICT --
            s_strict, _ = mask_scores(S, allowed_strict)

            # For single-point metrics (τ + NMS + TOP_K)
            keep_tau = np.where(s_strict >= TAU)[0]
            pb, ps = (boxes[keep_tau], s_strict[keep_tau]) if keep_tau.size > 0 else (
            np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
            if len(pb) > 0:
                kept = nms_xyxy(pb, ps, NMS_IOU)
                pb, ps = pb[kept], ps[kept]
                if TOP_K and len(ps) > TOP_K:
                    topk = ps.argsort()[::-1][:TOP_K]
                    pb, ps = pb[topk], ps[topk]

            tp, fp, fn, cov = match_and_score(pb, ps, gt_xyxy, IOU_MATCH)
            R = strict_rows[cname]
            R["TP"] += tp;
            R["FP"] += fp;
            R["FN"] += fn;
            R["covered"] += cov
            R["total_gt"] += len(gt_xyxy);
            R["images"] += 1;
            R["fp_count"] += fp

            # For AP: use ALL predictions after NMS (no τ filter, no TOP_K)
            if len(boxes) > 0:
                kept_all = nms_xyxy(boxes, s_strict, NMS_IOU) if len(boxes) > 0 else []
                if kept_all:
                    b_all = boxes[kept_all]
                    s_all = s_strict[kept_all]
                    for b_, s_ in zip(b_all, s_all):
                        ap_pred_strict[cname].append((img_id, float(s_), b_.astype(np.float32)))

            # -- RELAXED --
            s_relaxed, _ = mask_scores(S, allowed_relaxed)

            gkeep = np.where(s_relaxed >= TAU)[0]
            gb, gs = (boxes[gkeep], s_relaxed[gkeep]) if gkeep.size > 0 else (
            np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
            if len(gb) > 0:
                kept = nms_xyxy(gb, gs, NMS_IOU)
                gb, gs = gb[kept], gs[kept]
                if TOP_K and len(gs) > TOP_K:
                    gtop = gs.argsort()[::-1][:TOP_K]
                    gb, gs = gb[gtop], gs[gtop]

            tp, fp, fn, cov = match_and_score(gb, gs, gt_xyxy, IOU_MATCH)
            R = relaxed_rows[cname]
            R["TP"] += tp;
            R["FP"] += fp;
            R["FN"] += fn;
            R["covered"] += cov
            R["total_gt"] += len(gt_xyxy);
            R["images"] += 1;
            R["fp_count"] += fp

            # AP relaxed: ALL preds after NMS (no τ, no TOP_K)
            if len(boxes) > 0:
                kept_all = nms_xyxy(boxes, s_relaxed, NMS_IOU) if len(boxes) > 0 else []
                if kept_all:
                    b_all = boxes[kept_all]
                    s_all = s_relaxed[kept_all]
                    for b_, s_ in zip(b_all, s_all):
                        ap_pred_relaxed[cname].append((img_id, float(s_), b_.astype(np.float32)))

            # ---- sanity print ----
            print(f"[K={K}] [{cname}/{img_path.name}] props={len(embs)} "
                  f"max_strict={s_strict.max():.3f}  >={TAU:.2f}(strict)={(s_strict >= TAU).sum()}  "
                  f"max_relaxed={s_relaxed.max():.3f} >={TAU:.2f}(relaxed)={(s_relaxed >= TAU).sum()}")

            # ---------- VISUALIZE (STRICT) ----------
            keep_v = np.where(s_strict >= TAU_VIZ)[0]
            vb, vs = (boxes[keep_v], s_strict[keep_v]) if keep_v.size > 0 else (
            np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
            if len(vb) > 0:
                kept = nms_xyxy(vb, vs, NMS_IOU_VIS)
                vb, vs = vb[kept], vs[kept]
                if TOP_K_VIS and len(vs) > TOP_K_VIS:
                    topk = vs.argsort()[::-1][:TOP_K_VIS]
                    vb, vs = vb[topk], vs[topk]

            img_s = img.copy()
            draw = ImageDraw.Draw(img_s)
            W, H = img_s.size

            # GT in green
            for g in gt_xyxy:
                x1, y1, x2, y2 = (g * np.array([W, H, W, H], np.float32)).tolist()
                draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
                draw.text((x1, max(0, y1 - 16)), "GT", fill=(0, 255, 0), font=font)

            if len(vb) == 0:
                img_s = draw_top1_fallback(img_s, boxes, s_strict, TAU_VIZ, font, color=(255, 0, 0))
            else:
                for b, s in zip(vb, vs):
                    x1, y1, x2, y2 = (b * np.array([W, H, W, H], np.float32)).tolist()
                    draw.rectangle([x1, y1, x2, y2], outline=(255, 165, 0), width=3)
                    draw.text((x1, max(0, y1 - 16)), f"{cname}:{s:.2f}", fill=(255, 165, 0), font=font)

            (base_viz / "STRICT" / cname).mkdir(parents=True, exist_ok=True)
            img_s.save(base_viz / "STRICT" / cname / f"{img_path.stem}__tau{TAU_VIZ:.2f}_nms{NMS_IOU_VIS:.2f}.jpg")

            # ---------- VISUALIZE (RELAXED) ----------
            gkeep_v = np.where(s_relaxed >= TAU_VIZ)[0]
            gbv, gsv = (boxes[gkeep_v], s_relaxed[gkeep_v]) if gkeep_v.size > 0 else (
            np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
            if len(gbv) > 0:
                kept = nms_xyxy(gbv, gsv, NMS_IOU_VIS)
                gbv, gsv = gbv[kept], gsv[kept]
                if TOP_K_VIS and len(gsv) > TOP_K_VIS:
                    gtop = gsv.argsort()[::-1][:TOP_K_VIS]
                    gbv, gsv = gbv[gtop], gsv[gtop]

            img_r = img.copy()
            draw = ImageDraw.Draw(img_r)
            for g in gt_xyxy:
                x1, y1, x2, y2 = (g * np.array([W, H, W, H], np.float32)).tolist()
                draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
                draw.text((x1, max(0, y1 - 16)), "GT", fill=(0, 255, 0), font=font)

            if len(gbv) == 0:
                img_r = draw_top1_fallback(img_r, boxes, s_relaxed, TAU_VIZ, font, color=(135, 0, 200))
            else:
                for b, s in zip(gbv, gsv):
                    x1, y1, x2, y2 = (b * np.array([W, H, W, H], np.float32)).tolist()
                    draw.rectangle([x1, y1, x2, y2], outline=(0, 191, 255), width=3)
                    draw.text((x1, max(0, y1 - 16)), f"relaxed:{s:.2f}", fill=(0, 191, 255), font=font)

            (base_viz / "RELAXED" / cname).mkdir(parents=True, exist_ok=True)
            img_r.save(base_viz / "RELAXED" / cname / f"{img_path.stem}__tau{TAU_VIZ:.2f}_nms{NMS_IOU_VIS:.2f}.jpg")

        # ----- Compute AP@0.5 per class (STRICT/RELAXED) -----
        ap50_strict = compute_ap50(ap_pred_strict[cname], gts_by_image[cname], IOU_MATCH)
        ap50_relaxed = compute_ap50(ap_pred_relaxed[cname], gts_by_image[cname], IOU_MATCH)

        # ----- Write per-class CSVs (one row at τ + ap50) -----
        def write_csv(kind: str, row: Dict[str, int], ap50_value: float):
            outp = (base_metrics / kind / f"{cname}.csv")
            outp.parent.mkdir(parents=True, exist_ok=True)
            cov, fppi, prec, rec, f1 = metrics_from_row(row)
            with outp.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["tau", "coverage@0.5", "fppi", "precision", "recall", "f1@0.5", "ap50", "tp", "fp", "fn",
                            "total_gt", "images", "nms_iou", "K_per_GT"])
                w.writerow([f"{TAU:.2f}", f"{cov:.6f}", f"{fppi:.6f}", f"{prec:.6f}", f"{rec:.6f}", f"{f1:.6f}",
                            f"{ap50_value:.6f}", row["TP"], row["FP"], row["FN"], row["total_gt"], row["images"],
                            f"{NMS_IOU:.2f}", K])
            print(f"[K={K}] [saved] {kind} metrics -> {outp}")

        write_csv("STRICT", strict_rows[cname], ap50_strict)
        write_csv("RELAXED", relaxed_rows[cname], ap50_relaxed)

    # ----- Summary mAP50 over classes -----
    def write_map_summary(kind: str, ap_dict: Dict[str, float]):
        outp = (base_metrics / kind / "mAP50_summary.csv")
        classes = sorted(ap_dict.keys())
        vals = [ap_dict[c] for c in classes]
        mean_ap = float(np.mean(vals)) if vals else 0.0
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class", "ap50"])
            for c in classes:
                w.writerow([c, f"{ap_dict[c]:.6f}"])
            w.writerow(["mean", f"{mean_ap:.6f}"])
        print(f"[K={K}] [saved] {kind} mAP50={mean_ap:.6f} -> {outp}")

    ap_strict_all = {c: compute_ap50(ap_pred_strict[c], gts_by_image[c], IOU_MATCH) for c in class_names}
    ap_relaxed_all = {c: compute_ap50(ap_pred_relaxed[c], gts_by_image[c], IOU_MATCH) for c in class_names}
    write_map_summary("STRICT", ap_strict_all)
    write_map_summary("RELAXED", ap_relaxed_all)

    print(f"\n[K={K}] Done. Per-class CSVs -> '{base_metrics}/STRICT|RELAXED', visuals -> '{base_viz}/STRICT|RELAXED'.")


# ========= Main =========
def main():
    packs = load_pos_packs(OUT_IDX)

    # normalize PROTO_TOP_PER_GT into iterable
    Ks: Iterable[int] = PROTO_TOP_PER_GT if isinstance(PROTO_TOP_PER_GT, (list, tuple)) else [int(PROTO_TOP_PER_GT)]

    for K in Ks:
        evaluate_and_visualize_for_k(packs, K)

if __name__ == "__main__":
    main()