import os, csv, random, json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Iterable, Union
import numpy as np
import argparse
from collections import defaultdict

from PIL import Image, ImageOps, ImageDraw, ImageFont
import torch
import torchvision
from torchvision import transforms
import torchvision.transforms.functional as F

from pycparser.ply.yacc import default_lr
from sklearn.cluster import KMeans
from transformers import Owlv2Processor, Owlv2ForObjectDetection

from utils.model_utils import *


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

def boxes_cxcywh_to_xyxy_norm_tensor(a: torch.Tensor) -> torch.Tensor:
    """
    Convert boxes from (cx, cy, w, h) to (x1, y1, x2, y2) using PyTorch tensor.
    a: (N, 4) tensor on GPU or CPU
    returns: (N, 4) tensor
    """
    c = a[:, 0]
    d = a[:, 1]
    w = a[:, 2]
    h = a[:, 3]

    x1 = c - w / 2
    y1 = d - h / 2
    x2 = c + w / 2
    y2 = d + h / 2

    return torch.stack([x1, y1, x2, y2], dim=1)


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
    if len(boxes) == 0:
        return []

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


def get_consensus(args, class_emb_dicts):
    protos = {}
    for cname, E in class_emb_dicts.items():
        if args.proto == "topk_raw":
            e = l2norm_t(E, dim=-1).cpu().numpy().astype(np.float32)
            protos[cname] = e

        elif args.proto == "topk_cluster":
            num_clusters = args.num_clusters
            E_np = E.cpu().numpy().astype(np.float32)

            if len(E_np) <= num_clusters:
                num_clusters = len(E_np)

            kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
            kmeans.fit(E_np)
            labels = kmeans.fit_predict(E_np)

            centroids_mean = []
            for i in range(num_clusters):
                cluster_members = E_np[labels == i]
                if len(cluster_members) == 0:
                    continue
                else:
                    cluster_avg = cluster_members.mean(axis=0)
                centroids_mean.append(cluster_avg)

            protos[cname] = np.stack(centroids_mean, axis=0)

        elif args.proto == "topk_avg":
            e = l2norm_t(E, dim=-1).cpu().numpy().astype(np.float32)
            p = e.mean(axis=0)
            p /= (np.linalg.norm(p) + 1e-12)
            protos[cname] = p.astype(np.float32)

    return protos


def build_class_protos_topk(
        packs: Dict[str, dict],
        K: int,
        splits: Dict[str, Tuple[set, set]],
        group_name: Dict[str, List[str]],
        args: Optional[argparse.Namespace] = None,
) -> [Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    For each class, build a prototype by taking top-K IoU embeddings **per GT**
    from TRAIN images only (80%). Fallbacks to mean of all train embs if meta is missing.
    """
    group_emb_tot = defaultdict(list)
    class_emb_tot = {}
    for cname, obj in packs.items():
        embs: torch.Tensor = obj["embeddings"].float()
        meta: List[dict] = obj.get("metadata", [])
        if embs.numel() == 0 or not meta:
            # fallback: mean of all embs (L2->mean->L2)
            e = l2norm_t(embs, dim=-1).cpu().numpy().astype(np.float32)
            if e.size == 0:
                print(f"[proto/K={K}] {cname}: no embeddings; skipping.")
                continue
            p = e.mean(axis=0)
            p /= (np.linalg.norm(p) + 1e-12)
            # protos[cname] = p.astype(np.float32)
            print(f"[proto/K={K}] {cname}: fallback mean over ALL ({len(e)})")
            continue

        train_set, _ = splits[cname]
        # index entries that are in TRAIN images
        idx_train = [i for i, m in enumerate(meta) if m.get("image_path") in train_set]
        if not idx_train:
            # fallback: mean of all embs
            e = l2norm_t(embs, dim=-1).cpu().numpy().astype(np.float32)
            p = e.mean(axis=0)
            p /= (np.linalg.norm(p) + 1e-12)
            # protos[cname] = p.astype(np.float32)
            print(f"[proto/K={K}] {cname}: no train embs; fallback ALL ({len(e)})")
            continue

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

        gname = next(group for group, members in group_name.items() if cname in members)
        group_emb_tot[gname].append(embs.index_select(0, torch.tensor(selected, dtype=torch.long)))
        class_emb_tot[cname] = embs.index_select(0, torch.tensor(selected, dtype=torch.long))

    new_group_emb_tot = {}
    for tmp_gname, emb_list in group_emb_tot.items():
        new_group_emb_tot[tmp_gname] = torch.cat(emb_list, dim=0)
    protos_group = get_consensus(args, new_group_emb_tot)
    protos_class = get_consensus(args, class_emb_tot)

    print(
        f"[proto/K={K}] {cname}: train_imgs={len(train_set)}  groups={len(per_group)}  used_embs={len(selected)}")

    return protos_group, protos_class


def split_per_class_80_20(packs: Dict[str, dict]) -> Dict[str, Tuple[set, set]]:
    splits = {}
    for cname, obj in packs.items():
        meta: List[dict] = obj.get("metadata", [])
        images = sorted({m["image_path"] for m in meta})
        train, test = split_80_20(images)
        splits[cname] = (train, test)
        print(f"[split] {cname}: {len(train)}/{len(images)} train (80%)")
    return splits


def create_5fold_splits(packs: Dict[str, dict], seed: int = 42) -> Dict[int, Dict[str, Tuple[set, set]]]:
    class_imgs = {}
    for cname, obj in packs.items():
        meta: List[dict] = obj.get("metadata", [])
        images = sorted({m["image_path"] for m in meta})
        class_imgs[cname] = images

    splits = {i: {} for i in range(5)}

    for cname, images in class_imgs.items():
        n = len(images)
        fold_size = n // 5
        shuffled = list(images)
        random.Random(seed).shuffle(shuffled)

        for i in range(5):
            val_start = i * fold_size
            val_end = n if i == 4 else (i + 1) * fold_size
            val = set(shuffled[val_start:val_end])
            train = set(shuffled[:val_start] + shuffled[val_end:])
            splits[i][cname] = (train, val)
            print(f"[split] fold {i}, {cname}: {len(train)}/{n} train, {len(val)}/{n} val")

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
        # print(f"[groups] {gname}: members={ok if ok else []}  missing={miss if miss else []}")
    return groups_resolved


def load_cnn_for_class(cnn_dir: Path, cname: str, DEVICE):
    """Load model + best.json + transform config."""
    ckpt_path = cnn_dir/"model.pt"
    meta_path = cnn_dir/"best.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing CNN for {cname}: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    backbone = ckpt.get("backbone", meta.get("backbone", "mobilenet_v3_small"))
    crop_size = int(ckpt.get("crop_size", meta.get("crop",{}).get("size", 224)))
    context   = float(ckpt.get("context", meta.get("crop",{}).get("context", 0.10)))
    norm_imnet= bool(ckpt.get("normalize_imagenet", meta.get("normalize_imagenet", True)))

    from utils.model_utils import make_backbone
    model = make_backbone(backbone, 1).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    # eval transforms
    norm = transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) if norm_imnet \
           else transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    tf = transforms.Compose([
        transforms.Resize((crop_size, crop_size)),
        transforms.ToTensor(),
        norm,
    ])
    print(f"[CNN] {cname}: backbone={backbone} crop={crop_size} ctx={context:.2f} norm_imnet={norm_imnet}")
    return model, tf, crop_size, context

def norm_to_abs(xyxy_norm, w, h):
    x1 = float(xyxy_norm[0])*w; y1 = float(xyxy_norm[1])*h
    x2 = float(xyxy_norm[2])*w; y2 = float(xyxy_norm[3])*h
    x1,x2 = min(x1,x2), max(x1,x2)
    y1,y2 = min(y1,y2), max(y1,y2)
    return [x1,y1,x2,y2]

def expand_and_clamp_box(xyxy, w, h, ctx=0.10):
    x1,y1,x2,y2 = xyxy
    bw = max(1.0, x2-x1); bh = max(1.0, y2-y1)
    cx = (x1+x2)/2.0; cy=(y1+y2)/2.0
    bw2 = bw * (1.0 + 2*ctx); bh2 = bh * (1.0 + 2*ctx)
    x1n = max(0.0, cx - bw2/2.0)
    y1n = max(0.0, cy - bh2/2.0)
    x2n = min(float(w-1), cx + bw2/2.0)
    y2n = min(float(h-1), cy + bh2/2.0)
    return [x1n,y1n,x2n,y2n]


# original version
def crops_to_tensor(img: Image.Image, boxes_xyxy_norm: np.ndarray, tf: transforms.Compose, context: float) -> torch.Tensor:
    """Vectorized-ish: crop each box with context and stack into a batch tensor."""
    w,h = img.size
    crops = []
    for b in boxes_xyxy_norm:
        x1,y1,x2,y2 = norm_to_abs(b, w, h)
        if min(x2-x1, y2-y1) < 4:
            tile = Image.new("RGB", (max(4, int(x2-x1)), max(4, int(y2-y1))), (0,0,0))
            crops.append(tf(tile))
            continue
        x1n,y1n,x2n,y2n = expand_and_clamp_box([x1,y1,x2,y2], w, h, ctx=context)
        crop = img.crop((x1n,y1n,x2n,y2n))
        crops.append(tf(crop))
    if len(crops)==0:
        return torch.zeros((0,3,224,224), dtype=torch.float32)
    return torch.stack(crops, dim=0)

# def crops_to_tensor(img: Image.Image, boxes_xyxy_norm: np.ndarray, tf: transforms.Compose, DEVICE, context: float) -> torch.Tensor:
#     w, h = img.size
#     # PIL -> Tensor
#     img_tensor = F.to_tensor(img).unsqueeze(0) .to(DEVICE) # [1,3,H,W]
#
#     boxes_abs = []
#     for b in boxes_xyxy_norm:
#         x1,y1,x2,y2 = norm_to_abs(b, w, h)
#         x1n,y1n,x2n,y2n = expand_and_clamp_box([x1,y1,x2,y2], w, h, ctx=context)
#         boxes_abs.append([x1n, y1n, x2n, y2n])
#     if len(boxes_abs) == 0:
#         return torch.zeros((0,3,224,224), dtype=torch.float32, device=DEVICE)
#
#     boxes = torch.tensor(boxes_abs, dtype=torch.float32, device=DEVICE)
#     batch_idx = torch.zeros(len(boxes), dtype=torch.int32, device=DEVICE)
#     crops_out = []
#     chunk_size = 8192  # GPU 메모리에 맞게 조정
#     with torch.no_grad():
#         for i in range(0, len(boxes), chunk_size):
#             chunk = boxes[i:i + chunk_size]
#             crops_chunk = torchvision.ops.roi_align(
#                 img_tensor, [chunk],
#                 output_size=(224, 224),
#                 spatial_scale=1.0,
#                 aligned=True
#             ).cpu()
#             crops_out.append(crops_chunk)
#     crops = torch.cat(crops_out, dim=0)
#
#     return crops