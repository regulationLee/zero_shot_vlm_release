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


def main():
    index_dir = "./index/pos_factory.pt"
    tmp_index = torch.load(index_dir, map_location=DEVICE)
    print("debug")

if __name__ == "__main__":
    main()



# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
#
# import os, csv, glob, random
# from pathlib import Path
# from typing import Dict, List, Tuple, Any, DefaultDict
# from collections import defaultdict
# import numpy as np
# from PIL import Image, ImageOps, ImageDraw, ImageFont
# import torch
# from transformers import Owlv2Processor, Owlv2ForObjectDetection
#
# # ========= Paths / Config =========
# OUT_IDX     = Path("index").resolve()                           # where pos_*.pt live
# ENC_IMG_DIR = Path("encumbrance").resolve()                     # will auto-use encumbrance/images if present
# ENC_LBL_DIR = Path("new_sub_encumbrance_labels").resolve()      # new schema labels
#
# VIZ_DIR     = Path("viz_fixed_top_2").resolve()
# METRICS_DIR = Path("metrics_fixed_top_2").resolve()
#
# MODEL_NAME = "google/owlv2-large-patch14-ensemble"
# DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
# # Operating point
# TAU        = 0.90       # cosine >= TAU
# IOU_MATCH  = 0.30       # IoU for TP
# NMS_IOU    = 0.10       # NMS IoU
# MIN_AREA   = 0.0        # drop tiny boxes early (normalized area); 0 disables
#
# # Tiling (same as your miner)
# PATCH, OVERLAP = 1008, 500
# STRIDE, CORE   = PATCH-OVERLAP, 250
# DO_TILING      = True
#
# # NEW: Use top-K IoU crops PER GT when building prototypes (set K=1,2,3,...)
# PER_GT_K = 2
#
# # Seed
# RANDOM_SEED = 42
# random.seed(RANDOM_SEED)
# np.random.seed(RANDOM_SEED)
# torch.manual_seed(RANDOM_SEED)
#
# # ========= Evaluate ONLY at new_class level =========
# NEW_CLASS_TO_SUBCLASSES: Dict[str, List[str]] = {
#     "Tree": ["single_tree"],
#     "Forest": ["group_of_trees"],
#     "polytunnel_with_cover": ["polytunnel_with_cover"],
#     "polytunnel_no_cover": ["polytunnel_no_cover"],
#     "building": ["factory", "house"],  # mean(factory, house)
#     "with_crop": ["with_crop"],
#     "without_crop": ["without_crop"],
#     "mound": ["Headstone_without_Mound", "Mound_with_Headstone"],  # mean(both)
# }
#
# # Map new_class -> new YOLO ID in your relabeled GT
# NEW_CLASS_TO_ID: Dict[str, int] = {
#     "Tree": 0,
#     "Forest": 1,
#     "polytunnel_with_cover": 2,
#     "polytunnel_no_cover": 3,
#     "building": 4,
#     "with_crop": 5,
#     "without_crop": 6,
#     "mound": 7,
# }
#
# # Pack-name → sub-class aliases (to collect sub-class prototypes from pos_*.pt)
# SUBCLASS_ALIASES: Dict[str, List[str]] = {
#     "single_tree": ["single_tree", "tree", "tree_single"],
#     "group_of_trees": ["group_of_trees", "forest", "group_of_tree", "trees_group"],
#     "polytunnel_with_cover": ["polytunnel_with_cover", "polytunnel_cover", "polytunnel_w_cover", "polytunnel (cover)"],
#     "polytunnel_no_cover": ["polytunnel_no_cover", "polytunnel_frame", "polytunnel_nocover", "polytunnel (no cover)"],
#     "factory": ["factory", "factory_building", "industrial", "factory, house"],  # 'factory, house' contributes to both
#     "house": ["house", "residential", "factory, house"],
#     "with_crop": ["with_crop", "field_with_crop", "garden_with_crop"],
#     "without_crop": ["without_crop", "field_without_crop", "garden_without_crop", "bare_field"],
#     "Headstone_without_Mound": ["Headstone_without_Mound", "headstone_without_mound", "headstone"],
#     "Mound_with_Headstone": ["Mound_with_Headstone", "mound_with_headstone", "mound"],
# }
#
# def canonical(s: str) -> str:
#     s = s.strip().lower()
#     for ch in ",;/\\|":
#         s = s.replace(ch, " ")
#     s = s.replace("-", "_")
#     s = "_".join([t for t in s.split() if t])
#     return s
#
# # ========= Utils =========
# def l2norm_t(x: torch.Tensor, dim=-1, eps=1e-8):
#     return x / x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps)
#
# def cosine_mat(E: np.ndarray, P: np.ndarray) -> np.ndarray:
#     return (E @ P.T).astype(np.float32)
#
# def boxes_cxcywh_to_xyxy_norm(a: np.ndarray) -> np.ndarray:
#     c=a[:,0]; d=a[:,1]; w=a[:,2]; h=a[:,3]
#     return np.stack([c-w/2,d-h/2,c+w/2,d+h/2],axis=1).astype(np.float32)
#
# def iou_xyxy(A,B):
#     if A.size==0 or B.size==0: return np.zeros((A.shape[0],B.shape[0]),np.float32)
#     a=A[:,None,:]; b=B[None,:,:]
#     ix1=np.maximum(a[...,0],b[...,0]); iy1=np.maximum(a[...,1],b[...,1])
#     ix2=np.minimum(a[...,2],b[...,2]); iy2=np.minimum(a[...,3],b[...,3])
#     iw=np.clip(ix2-ix1,0,None); ih=np.clip(iy2-iy1,0,None); inter=iw*ih
#     ua=(a[...,2]-a[...,0])*(a[...,3]-a[...,1])+(b[...,2]-b[...,0])*(b[...,3]-b[...,1])-inter+1e-8
#     return (inter/ua).astype(np.float32)
#
# def nms_xyxy(boxes, scores, iou_thr):
#     if len(boxes)==0: return []
#     order = scores.argsort()[::-1]; keep=[]
#     while order.size>0:
#         i=order[0]; keep.append(i)
#         rest=order[1:]
#         if rest.size==0: break
#         ious=iou_xyxy(boxes[i:i+1], boxes[rest]).reshape(-1)
#         rest=rest[ious<=iou_thr]; order=rest
#     return keep
#
# def read_gt_yolo(txt: Path) -> np.ndarray:
#     if not txt.exists(): return np.zeros((0,5),np.float32)
#     out=[]
#     for ln in txt.read_text(encoding="utf-8").splitlines():
#         p=ln.split()
#         if len(p)<5: continue
#         try:
#             cid=int(float(p[0])); cx,cy,w,h=map(float,p[1:5]); out.append((cid,cx,cy,w,h))
#         except: pass
#     return np.array(out,np.float32) if out else np.zeros((0,5),np.float32)
#
# def load_image(path: Path) -> Image.Image:
#     return ImageOps.exif_transpose(Image.open(path).convert("RGB"))
#
# def ensure_dirs():
#     (VIZ_DIR/"STRICT").mkdir(parents=True, exist_ok=True)
#     (METRICS_DIR/"STRICT").mkdir(parents=True, exist_ok=True)
#
# def get_encumbrance_image_dir() -> Path:
#     if (ENC_IMG_DIR/"images").exists():
#         return ENC_IMG_DIR/"images"
#     return ENC_IMG_DIR
#
# # ========= Model =========
# proc  = Owlv2Processor.from_pretrained(MODEL_NAME)
# model = Owlv2ForObjectDetection.from_pretrained(MODEL_NAME).to(DEVICE).eval()
#
# @torch.no_grad()
# def infer_boxes_and_embs(images: Image.Image):
#     inp = proc(images=images, return_tensors="pt").to(DEVICE)
#     fmap = model.image_embedder(inp.pixel_values)[0]
#     B,h,w,D=fmap.shape; feats=fmap.reshape(1,h*w,D)
#     pred=model.box_predictor(feats,feature_map=fmap)[0].detach().cpu().numpy()
#     _,cls=model.class_predictor(feats)
#     boxes=np.clip(boxes_cxcywh_to_xyxy_norm(pred),0.0,1.0)
#     embs=l2norm_t(cls[0].float(),dim=-1).cpu().numpy().astype(np.float32)
#     return boxes, embs
#
# def run_detector_with_tiling(images, do_tiles=True):
#     W,H=images.size; all_boxes=[]; all_embs=[]
#     # full-frame
#     b,e=infer_boxes_and_embs(images); all_boxes.append(b); all_embs.append(e)
#     # tiles
#     if do_tiles:
#         xs=list(range(0,max(W-PATCH,0)+1,STRIDE)); ys=list(range(0,max(H-PATCH,0)+1,STRIDE))
#         if W>PATCH and xs[-1]!=W-PATCH: xs.append(W-PATCH)
#         if H>PATCH and ys[-1]!=H-PATCH: ys.append(H-PATCH)
#         if W<=PATCH: xs=[0]
#         if H<=PATCH: ys=[0]
#         for y0 in ys:
#             for x0 in xs:
#                 tile=images.crop((x0,y0,x0+PATCH,y0+PATCH))
#                 tb,te=infer_boxes_and_embs(tile)
#                 if tb.shape[0]==0: continue
#                 px=np.stack([tb[:,0]*PATCH+x0,tb[:,1]*PATCH+y0,
#                              tb[:,2]*PATCH+x0,tb[:,3]*PATCH+y0],axis=1)
#                 gb=px/np.array([W,H,W,H],np.float32)
#                 cx=(tb[:,0]+tb[:,2])*0.5*PATCH; cy=(tb[:,1]+tb[:,3])*0.5*PATCH
#                 in_core=(cx>=CORE)&(cx<=PATCH-CORE)&(cy>=CORE)&(cy<=PATCH-CORE)
#                 if in_core.any():
#                     gb=gb[in_core]; te=te[in_core]; all_boxes.append(gb); all_embs.append(te)
#     if len(all_boxes)==0:
#         return np.zeros((0,4),np.float32),np.zeros((0,1280),np.float32)
#     B=np.concatenate(all_boxes,0); E=np.concatenate(all_embs,0)
#     if MIN_AREA>0.0 and len(B)>0:
#         areas=(B[:,2]-B[:,0])*(B[:,3]-B[:,1])
#         keep=np.where(areas>=MIN_AREA)[0]
#         B=B[keep]; E=E[keep]
#     return B,E
#
# # ========= Packs / Prototypes =========
# def load_pos_packs(idx_dir: Path):
#     packs={}
#     for p in sorted(idx_dir.glob("pos_*.pt")):
#         obj=torch.load(p,map_location="cpu")
#         cname=obj.get("class",p.stem.replace("pos_",""))
#         packs[cname]=obj
#     if not packs:
#         raise RuntimeError(f"No pos_*.pt found in {idx_dir}")
#     return packs
#
# def map_pack_to_subclasses(pack_name: str) -> List[str]:
#     """Return which sub-classes this pack contributes to (can be multiple)."""
#     can = canonical(pack_name)
#     hits=[]
#     for subc, aliases in SUBCLASS_ALIASES.items():
#         for a in aliases:
#             if canonical(a) in can or can in canonical(a):
#                 hits.append(subc)
#                 break
#     return sorted(list(set(hits)))
#
# def _select_top_k_per_gt(meta: List[dict], k: int) -> List[int]:
#     """
#     From metadata entries, pick up to k indices per GT (by highest IoU).
#     Returns a list of indices (unique, order not guaranteed).
#     """
#     buckets: DefaultDict[int, List[Tuple[float,int]]] = defaultdict(list)
#     for i, m in enumerate(meta):
#         gid = int(m.get("gt_id", -1))
#         iou = float(m.get("iou", 0.0))
#         buckets[gid].append((iou, i))
#     idx = []
#     for gid, pairs in buckets.items():
#         pairs.sort(key=lambda t: t[0], reverse=True)  # highest IoU first
#         take = min(k, len(pairs))
#         idx.extend([pairs[j][1] for j in range(take)])
#     # ensure unique & stable order
#     idx = sorted(set(idx))
#     return idx
#
# def build_newclass_prototypes(packs):
#     """
#     Build per-subclass prototypes from TOP-K IoU embeddings per GT in each pack,
#     then average into new_class prototypes.
#     """
#     # 1) collect per-pack prototypes using top-K-per-GT subset
#     pack_protos: Dict[str, np.ndarray] = {}
#     for cname, obj in packs.items():
#         embs: torch.Tensor = obj["embeddings"].float()
#         meta: List[dict]   = obj.get("metadata", [])
#         N = int(embs.shape[0])
#         if N == 0:
#             print(f"[warn] empty embeddings for {cname}, skipping.")
#             continue
#
#         if not meta or len(meta) != N:
#             print(f"[warn] metadata missing/mismatch for {cname} (meta={len(meta)} vs emb={N}); using ALL embeddings.")
#             idx_list = list(range(N))
#         else:
#             idx_list = _select_top_k_per_gt(meta, PER_GT_K)
#             if not idx_list:
#                 # fallback: all embeddings
#                 idx_list = list(range(N))
#
#         # Safe tensor indexing (avoid negative-stride numpy pitfalls)
#         idx_t = torch.tensor(idx_list, dtype=torch.long, device=embs.device)
#         sel = embs.index_select(0, idx_t)
#
#         # L2 → mean → L2
#         E = l2norm_t(sel, dim=-1).cpu().numpy().astype(np.float32)
#         p = E.mean(axis=0)
#         p = p / (np.linalg.norm(p) + 1e-12)
#         pack_protos[cname] = p.astype(np.float32)
#         print(f"[pack] {cname}: emb={N} -> per-GT topK={PER_GT_K} used (selected {len(idx_list)})")
#
#     # 2) aggregate into per-subclass prototypes
#     sub_to_vecs: DefaultDict[str, List[np.ndarray]] = defaultdict(list)
#     for cname, p in pack_protos.items():
#         subs = map_pack_to_subclasses(cname)
#         if not subs:
#             print(f"[warn] pack '{cname}' did not match any known sub-class; edit SUBCLASS_ALIASES if needed.")
#         for s in subs:
#             sub_to_vecs[s].append(p)
#
#     sub_protos: Dict[str, np.ndarray] = {}
#     for sub, vecs in sub_to_vecs.items():
#         if not vecs: continue
#         m = np.stack(vecs, 0).mean(axis=0)
#         m /= (np.linalg.norm(m) + 1e-12)
#         sub_protos[sub] = m.astype(np.float32)
#         print(f"[subproto] {sub}: from {len(vecs)} pack-protos")
#
#     # 3) average per new_class from its sub-classes
#     newclass_protos: Dict[str, np.ndarray] = {}
#     for newc, members in NEW_CLASS_TO_SUBCLASSES.items():
#         vecs = [sub_protos[s] for s in members if s in sub_protos]
#         if not vecs:
#             print(f"[warn] new_class '{newc}' has no available sub-class prototypes (missing: {members}).")
#             continue
#         m = np.stack(vecs, 0).mean(axis=0)
#         m /= (np.linalg.norm(m) + 1e-12)
#         newclass_protos[newc] = m.astype(np.float32)
#         print(f"[newproto] {newc}: mean of {len(vecs)} sub-protos ({', '.join([s for s in members if s in sub_protos])})")
#
#     return newclass_protos
#
# # ========= Metrics =========
# def match_and_score(pb_xyxy, gt_xyxy, iou_thr):
#     """Greedy 1-1 match by IoU threshold."""
#     if len(pb_xyxy)==0 and len(gt_xyxy)==0: return 0,0,0,0
#     if len(pb_xyxy)==0: return 0,0,len(gt_xyxy),0
#     if len(gt_xyxy)==0: return 0,len(pb_xyxy),0,0
#     ious=iou_xyxy(pb_xyxy,gt_xyxy)     # [P,G]
#     matched=set(); tp=fp=0
#     order=np.arange(len(pb_xyxy))      # already filtered/nms'ed
#     for p in order:
#         g=int(np.argmax(ious[p]))
#         if ious[p,g]>=iou_thr and g not in matched:
#             matched.add(g); tp+=1
#         else:
#             fp+=1
#     fn=len(gt_xyxy)-len(matched); covered=len(matched)
#     return tp,fp,fn,covered
#
# def init_res_row():
#     return {"TP":0,"FP":0,"FN":0,"covered":0,"total_gt":0,"images":0,"fp_count":0}
#
# def metrics_from_row(R):
#     TP,FP,FN = R["TP"],R["FP"],R["FN"]
#     prec = TP/(TP+FP) if (TP+FP)>0 else 0.0
#     rec  = TP/(TP+FN) if (TP+FN)>0 else 0.0
#     f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
#     cov  = R["covered"]/R["total_gt"] if R["total_gt"]>0 else 0.0
#     fppi = R["fp_count"]/R["images"] if R["images"]>0 else 0.0
#     return cov, fppi, prec, rec, f1
#
# # ========= Viz =========
# def draw_preds_and_gt(images, boxes_pred, scores, gt_boxes, label_str, font,
#                       col_pred=(255,165,0), col_gt=(0,255,0)):
#     W,H = images.size
#     dr = ImageDraw.Draw(images)
#     # GT
#     for g in gt_boxes:
#         x1,y1,x2,y2 = (g * np.array([W,H,W,H], np.float32)).tolist()
#         dr.rectangle([x1,y1,x2,y2], outline=col_gt, width=3)
#         dr.text((x1, max(0,y1-16)), "GT", fill=col_gt, font=font)
#     # Predictions
#     for b,s in zip(boxes_pred, scores):
#         x1,y1,x2,y2 = (b * np.array([W,H,W,H], np.float32)).tolist()
#         dr.rectangle([x1,y1,x2,y2], outline=col_pred, width=3)
#         dr.text((x1, max(0,y1-16)), f"{label_str}:{s:.2f}", fill=col_pred, font=font)
#     return images
#
# # ========= Evaluation =========
# def evaluate_on_encumbrance():
#     ensure_dirs()
#
#     packs = load_pos_packs(OUT_IDX)
#     new_protos = build_newclass_prototypes(packs)
#     if not new_protos:
#         print("No new_class prototypes built. Exiting.")
#         return
#
#     new_class_names = sorted(new_protos.keys())
#     P = np.stack([new_protos[c] for c in new_class_names], 0)  # [C,D]
#     name_to_idx = {c:i for i,c in enumerate(new_class_names)}
#
#     # Fonts/colors
#     try:
#         font = ImageFont.truetype("DejaVuSans.ttf", 16)
#     except:
#         font = ImageFont.load_default()
#     palette = [
#         (255, 99, 71), (135, 206, 250), (60, 179, 113), (238, 130, 238),
#         (255, 215, 0), (0, 191, 255), (255, 165, 0), (106, 90, 205),
#         (220, 20, 60), (72, 209, 204), (154, 205, 50), (199, 21, 133)
#     ]
#     color_map = {c: palette[i % len(palette)] for i,c in enumerate(new_class_names)}
#
#     # Per-class accumulators + per-image logs
#     per_class_rows : Dict[str, Dict[str,int]] = {c: init_res_row() for c in new_class_names}
#     per_image_logs : Dict[str, List[List[Any]]] = {c: [] for c in new_class_names}
#
#     # Encumbrance image list
#     img_dir = get_encumbrance_image_dir()
#     img_paths = []
#     for ext in ("*.jpg","*.JPG","*.png","*.PNG","*.jpeg","*.JPEG","*.tif","*.tiff"):
#         img_paths += list(img_dir.rglob(ext))
#     img_paths = sorted(img_paths)
#     if not img_paths:
#         print(f"[warn] No images found under {img_dir}")
#         return
#     print(f"[info] Found {len(img_paths)} encumbrance images under {img_dir}")
#
#     # Evaluate per image
#     for img_path in img_paths:
#         try:
#             images = load_image(img_path)
#         except Exception as e:
#             print(f"[skip] Could not open {img_path}: {e}")
#             continue
#
#         # proposals
#         boxes, embs = run_detector_with_tiling(images, DO_TILING)
#
#         # GT (new schema) once per image, grouped by new_class id, and converted to xyxy
#         gt_all = read_gt_yolo(ENC_LBL_DIR / f"{img_path.stem}.txt")
#         gt_by_id: Dict[int, np.ndarray] = {}
#         if gt_all.shape[0] > 0:
#             g_ids  = gt_all[:, 0].astype(int)
#             g_xyxy = boxes_cxcywh_to_xyxy_norm(gt_all[:, 1:5].astype(np.float32))
#             for cid in np.unique(g_ids):
#                 gt_by_id[cid] = g_xyxy[g_ids == cid]
#
#         if len(embs)==0:
#             for newc in new_class_names:
#                 yid = NEW_CLASS_TO_ID.get(newc, None)
#                 if yid is None: continue
#                 gt_xyxy = gt_by_id.get(yid, np.zeros((0,4), np.float32))
#                 R = per_class_rows[newc]
#                 R["images"]   += 1
#                 R["total_gt"] += len(gt_xyxy)
#                 per_image_logs[newc].append([img_path.name, 0, 0, len(gt_xyxy), len(gt_xyxy), 0, f"{0.0:.4f}"])
#                 # empty prediction CSV
#                 pred_dir = METRICS_DIR/"STRICT"/newc/"predictions"
#                 pred_dir.mkdir(parents=True, exist_ok=True)
#                 with (pred_dir/f"{img_path.stem}.csv").open("w", newline="") as f:
#                     w = csv.writer(f); w.writerow(["x1","y1","x2","y2","score"])
#             print(f"[{img_path.name}] proposals=0")
#             continue
#
#         # Proposals exist: normalize and score against new_class prototypes
#         E = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
#         S_all = cosine_mat(E, P)  # [N, C(new_classes)]
#
#         # For each new_class
#         for newc in new_class_names:
#             yid = NEW_CLASS_TO_ID.get(newc, None)
#             if yid is None:
#                 continue
#
#             gt_xyxy = gt_by_id.get(yid, np.zeros((0,4), np.float32))
#             ci  = name_to_idx[newc]
#             sco = S_all[:, ci]
#             keep_idx = np.where(sco >= TAU)[0]
#             if keep_idx.size > 0:
#                 pb = boxes[keep_idx]
#                 ps = sco[keep_idx]
#                 kept = nms_xyxy(pb, ps, NMS_IOU)
#                 pb, ps = pb[kept], ps[kept]
#             else:
#                 pb = np.zeros((0,4), np.float32)
#                 ps = np.zeros((0,), np.float32)
#
#             tp, fp, fn, covered = match_and_score(pb, gt_xyxy, IOU_MATCH)
#             R = per_class_rows[newc]
#             R["TP"] += tp; R["FP"] += fp; R["FN"] += fn; R["covered"] += covered
#             R["total_gt"] += len(gt_xyxy); R["images"] += 1; R["fp_count"] += fp
#             max_s = float(ps.max()) if ps.size else 0.0
#             per_image_logs[newc].append([img_path.name, tp, fp, fn, len(gt_xyxy), len(ps), f"{max_s:.4f}"])
#
#             # Save per-image predictions CSV (per new_class)
#             pred_dir = METRICS_DIR/"STRICT"/newc/"predictions"
#             pred_dir.mkdir(parents=True, exist_ok=True)
#             with (pred_dir/f"{img_path.stem}.csv").open("w", newline="") as f:
#                 w = csv.writer(f)
#                 w.writerow(["x1","y1","x2","y2","score"])   # normalized xyxy + cosine score
#                 for b, s in zip(pb, ps):
#                     w.writerow([
#                         f"{float(b[0]):.6f}",
#                         f"{float(b[1]):.6f}",
#                         f"{float(b[2]):.6f}",
#                         f"{float(b[3]):.6f}",
#                         f"{float(s):.6f}",
#                     ])
#
#             # Visualization per new_class
#             out_dir = VIZ_DIR/"STRICT"/newc
#             out_dir.mkdir(parents=True, exist_ok=True)
#             img_v = images.copy()
#             img_v = draw_preds_and_gt(img_v, pb, ps, gt_xyxy, newc, font,
#                                       col_pred=color_map[newc], col_gt=(0,255,0))
#             img_v.save(out_dir / f"{img_path.stem}__{newc}__tau{TAU:.2f}_nms{NMS_IOU:.2f}.jpg")
#
#         print(f"[{img_path.name}] props={len(embs)}  max_cos={S_all.max():.3f}  kept_any={(S_all.max(axis=1)>=TAU).sum()}")
#
#     # ======= Write metrics =======
#     (METRICS_DIR/"STRICT").mkdir(parents=True, exist_ok=True)
#     for newc in new_class_names:
#         if newc not in NEW_CLASS_TO_ID:
#             continue
#
#         # Per-image CSV (one row per image for this new_class)
#         per_img_csv = METRICS_DIR/"STRICT"/f"{newc}__per_image.csv"
#         with per_img_csv.open("w", newline="") as f:
#             w = csv.writer(f)
#             w.writerow(["image","tp","fp","fn","gt","n_pred","max_score","tau","nms_iou","iou_match"])
#             for row in per_image_logs[newc]:
#                 w.writerow(row + [f"{TAU:.2f}", f"{NMS_IOU:.2f}", f"{IOU_MATCH:.2f}"])
#         print(f"[saved] per-image metrics -> {per_img_csv}")
#
#         # Summary CSV (single row at TAU)
#         R = per_class_rows[newc]
#         cov,fppi,prec,rec,f1 = metrics_from_row(R)
#         summary_csv = METRICS_DIR/"STRICT"/f"{newc}__summary.csv"
#         with summary_csv.open("w", newline="") as f:
#             w = csv.writer(f)
#             w.writerow(["tau","coverage@IoU","fppi","precision","recall","f1","tp","fp","fn","total_gt","images","nms_iou","iou_match"])
#             w.writerow([f"{TAU:.2f}", f"{cov:.6f}", f"{fppi:.6f}", f"{prec:.6f}", f"{rec:.6f}", f"{f1:.6f}",
#                         R["TP"], R["FP"], R["FN"], R["total_gt"], R["images"], f"{NMS_IOU:.2f}", f"{IOU_MATCH:.2f}"])
#         print(f"[saved] summary metrics -> {summary_csv}")
#
#     print("\nDone. Visuals -> 'viz_fixed_5/STRICT/<new_class>/', metrics -> 'metrics_fixed_5/STRICT/'.")
#
# # ========= Main =========
# def main():
#     evaluate_on_encumbrance()
#
# if __name__ == "__main__":
#     main()
