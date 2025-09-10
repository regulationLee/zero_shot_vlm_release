from pathlib import Path
import os, glob, time
from typing import Dict, Tuple
import torch, numpy as np
from PIL import Image, ImageOps
from transformers import Owlv2Processor, Owlv2ForObjectDetection

# ------- config -------
SRC_ROOT   = Path("/home/dromii_shared/obstacle_subclass").resolve()
OUT_IDX    = Path("index").resolve()
OUT_CROPS  = Path("crops").resolve()
MODEL_NAME = "google/owlv2-large-patch14-ensemble"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TAU        = 0.65       # IoU threshold for positives
MAX_PER_GT = 5          # cap per GT
DEDUP_IOU  = 0.80       # drop near-duplicates among picks

# Tiling params
PATCH, OVERLAP = 1008, 500
STRIDE, CORE   = PATCH-OVERLAP, 250
# NEW: tile for everything EXCEPT these classes
TILE_EXCEPT = {"group_of_trees"}  # case-insensitive compare


# ------- tiny utils -------
def l2norm(x: torch.Tensor, dim=-1, eps=1e-8):
    return x / x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps)


def boxes_cxcywh_to_xyxy(a: np.ndarray) -> np.ndarray:
    c = a[:, 0]
    d = a[:, 1]
    w = a[:, 2]
    h = a[:, 3]
    return np.stack([c - w / 2, d - h / 2, c + w / 2, d + h / 2], axis=1).astype(np.float32)


def iou_mat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if A.size == 0 or B.size == 0: return np.zeros((A.shape[0], B.shape[0]), np.float32)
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


def iou_one(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    iw = max(x2 - x1, 0.0)
    ih = max(y2 - y1, 0.0)
    inter = iw * ih

    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-8
    return float(inter / ua)


def read_gt_yolo(txt: Path) -> np.ndarray:
    if not txt.exists(): return np.zeros((0, 5), np.float32)
    out = []
    for ln in txt.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if len(p) < 5: continue
        try:
            cid = int(float(p[0]))
            cx, cy, w, h = map(float, p[1:5])
            out.append((cid, cx, cy, w, h))
        except:
            pass
    return np.array(out, np.float32) if out else np.zeros((0, 5), np.float32)


# ------- model -------
proc = Owlv2Processor.from_pretrained(MODEL_NAME)
model = Owlv2ForObjectDetection.from_pretrained(MODEL_NAME).to(DEVICE).eval()


def infer(img: Image.Image) -> Tuple[np.ndarray, torch.Tensor]:
    inp = proc(images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        fmap = model.image_embedder(inp.pixel_values)[0]  # [1,h,w,D]
        B, h, w, D = fmap.shape
        feats = fmap.reshape(1, h * w, D)
        pred = model.box_predictor(feats, feature_map=fmap)[0].cpu().numpy()  # cxcywh norm
        _, cls = model.class_predictor(feats)

    boxes = np.clip(boxes_cxcywh_to_xyxy(pred), 0.0, 1.0)  # xyxy norm
    embs = l2norm(cls[0].float(), dim=-1).cpu().to(torch.float32)  # [N,E]
    return boxes, embs


def mine_image(img_p: Path, lbl_p: Path, class_name: str, do_tiles: bool, store: Dict[str, Dict[str, list]]):
    # EXIF-stable single load (reuse for crops)
    orig = ImageOps.exif_transpose(Image.open(img_p).convert("RGB"))
    W, H = orig.size

    gts = read_gt_yolo(lbl_p)
    if gts.shape[0] == 0:
        return

    gt_xyxy = np.clip(boxes_cxcywh_to_xyxy(gts[:, 1:5]), 0.0, 1.0)
    per_gt = {i: [] for i in range(gt_xyxy.shape[0])}

    # full image
    boxes, embs = infer(orig)
    if boxes.shape[0]:
        ious = iou_mat(boxes, gt_xyxy)
        max_i = ious.argmax(1)
        max_v = ious.max(1)
        for pidx in range(boxes.shape[0]):
            gid = int(max_i[pidx])
            iou = float(max_v[pidx])
            if iou < TAU:
                continue

            x1, y1, x2, y2 = (boxes[pidx] * np.array([W, H, W, H], np.float32))
            per_gt[gid].append({
                "iou": iou,
                "box": boxes[pidx].copy(),
                "crop": (float(x1), float(y1), float(x2), float(y2)),
                "emb": embs[pidx].clone(),
                "route": "full"
            })

    # tiles (for all classes except those in TILE_EXCEPT)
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
                tile = orig.crop((x0, y0, x0 + PATCH, y0 + PATCH))
                tboxes, tembs = infer(tile)
                if tboxes.shape[0] == 0:
                    continue
                # tile→global
                px = np.stack([
                    tboxes[:, 0] * PATCH + x0, tboxes[:, 1] * PATCH + y0,
                    tboxes[:, 2] * PATCH + x0, tboxes[:, 3] * PATCH + y0
                ], axis=1)

                gboxes = px / np.array([W, H, W, H], np.float32)

                # core gate
                cx = (tboxes[:, 0] + tboxes[:, 2]) * 0.5 * PATCH
                cy = (tboxes[:, 1] + tboxes[:, 3]) * 0.5 * PATCH
                in_core = (cx >= CORE) & (cx <= PATCH - CORE) & (cy >= CORE) & (cy <= PATCH - CORE)
                if not in_core.any():
                    continue

                ious = iou_mat(gboxes, gt_xyxy)
                max_i = ious.argmax(1)
                max_v = ious.max(1)
                for pidx in range(gboxes.shape[0]):
                    if not in_core[pidx]:
                        continue

                    gid = int(max_i[pidx])
                    iou = float(max_v[pidx])

                    if iou < TAU:
                        continue

                    x1, y1, x2, y2 = px[pidx]
                    per_gt[gid].append({
                        "iou": iou,
                        "box": gboxes[pidx].copy(),
                        "crop": (float(x1), float(y1), float(x2), float(y2)),
                        "emb": tembs[pidx].clone(),
                        "route": "tile"
                    })

    # select & save (≤ MAX_PER_GT, dedup)
    cls_dir = OUT_CROPS / class_name;
    cls_dir.mkdir(parents=True, exist_ok=True)
    base = img_p.stem
    pos_embs, pos_meta = store[class_name]["embs"], store[class_name]["meta"]

    for gid, cand in per_gt.items():
        if not cand:
            continue

        cand.sort(key=lambda d: (d["iou"], (d["crop"][2] - d["crop"][0]) * (d["crop"][3] - d["crop"][1])), reverse=True)

        picks = []
        taken = []
        for it in cand:
            if any(iou_one(it["box"], t) >= DEDUP_IOU for t in taken):
                continue

            picks.append(it);
            taken.append(it["box"])
            if len(picks) >= MAX_PER_GT:
                break

        for k, it in enumerate(picks):
            x1, y1, x2, y2 = it["crop"]
            cpath = cls_dir / f"{base}_gt{gid}_pos_{k}.jpg"
            orig.crop((x1, y1, x2, y2)).save(cpath)  # crop from EXIF-fixed single load
            pos_embs.append(it["emb"])
            pos_meta.append({
                "image_path": str(img_p),
                "class": class_name,
                "gt_id": int(gid),
                "role": "pos",
                "iou": float(it["iou"]),
                "box_norm": [float(v) for v in it["box"].tolist()],
                "crop_path": str(cpath),
                "route": it["route"],
            })


def main():
    OUT_IDX.mkdir(parents=True, exist_ok=True)
    OUT_CROPS.mkdir(parents=True, exist_ok=True)
    store: Dict[str, Dict[str, list]] = {}

    # init store per class present
    for sub in sorted(SRC_ROOT.iterdir()):
        if sub.is_dir() and (sub / "images").is_dir() and (sub / "labels").is_dir():
            store[sub.name] = {"embs": [], "meta": []}

    # process
    for sub in sorted(SRC_ROOT.iterdir()):
        if not sub.is_dir():
            continue

        if not ((sub / "images").is_dir() and (sub / "labels").is_dir()):
            continue

        cname = sub.name
        do_tiles = (cname.lower() not in TILE_EXCEPT)  # <= tile for all EXCEPT group_of_trees

        imgs = []
        for ext in ("*.jpg", "*.JPG", "*.png", "*.PNG", "*.jpeg", "*.JPEG", "*.tif", "*.tiff"):
            imgs += glob.glob(str((sub / "images") / ext))

        imgs = sorted(map(Path, imgs))
        for p in imgs:
            lbl = sub / "labels" / (p.stem + ".txt")
            if lbl.exists():
                mine_image(p, lbl, cname, do_tiles, store)

        # save per-class pack
        embs = store[cname]["embs"]
        meta = store[cname]["meta"]
        if embs:
            torch.save({
                "embeddings": torch.stack(embs).to(torch.float32),
                "metadata": meta,
                "model_id": MODEL_NAME,
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "class": cname,
                "params": {"iou_thr": TAU, "max_per_gt": MAX_PER_GT,
                           "tiling_except": list(TILE_EXCEPT), "patch": PATCH, "overlap": OVERLAP, "core": CORE}
            }, OUT_IDX / f"pos_{cname}.pt")
        print(f"[{cname}] pos={len(embs)}")

    print("Done.")


main()