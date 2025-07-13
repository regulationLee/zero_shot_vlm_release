import os
import json
import pandas as pd
from pathlib import Path

import torch
from torchvision.ops import nms
from transformers import Owlv2Processor, Owlv2ForObjectDetection
from PIL import Image, ImageDraw, ImageFont

# 설정
IMAGE_DIR = Path("dataset/img")
OUTPUT_DIR = Path("results/prediction_with_multiple_text")
TARGET_SIZE = 768
TEXT_THRESHOLD = 0.3
IOU_THRESHOLD = 0.5

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

QUERY_PROMPTS = {
    "Tomb": [
        "Korean burial mound", "ancient tomb site", "grave mound",
        "traditional burial mound", "burial site covered with grass"
    ],
    "Tree": [
        "isolated tree canopy", "deciduous tree", "single tall tree",
        "green leafed tree", "mature oak tree"
    ],
    "Greenhouse": [
        "plastic greenhouse", "glass greenhouse structure", "hoop house greenhouse",
        "abandoned greenhouse frame", "greenhouse with plastic cover"
    ],
    "Building": [
        "single story building", "flat roof house", "residential building structure",
        "industrial shed building", "roofed concrete building"
    ],
    "Field": [
        "agricultural field", "plowed farmland", "cultivated crop field",
        "rice paddy field", "open grass field"
    ],
    "Container": [
        "shipping container", "cargo container", "metal storage container",
        "freight container box", "stacked container unit"
    ]
}

COLOR_MAP = {
    "Tomb":       (0,   0, 255),
    "Tree":       (0, 255,   0),
    "Greenhouse": (255, 0,   0),
    "Building":   (0, 255, 255),
    "Field":      (255, 0, 255),
    "Container":  (255, 255,   0),
}

# 모델 및 프로세서 로드
processor = Owlv2Processor.from_pretrained(
    "google/owlv2-large-patch14-ensemble",
    image_size=TARGET_SIZE
)
model = Owlv2ForObjectDetection.from_pretrained(
    "google/owlv2-large-patch14-ensemble"
).to(DEVICE).eval()

# 출력 폴더 준비
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
font = ImageFont.load_default()
csv_records = []

# 이미지 반복
for img_path in IMAGE_DIR.glob("*"):
    if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    print(f"\n▶ Processing {img_path.name} …")
    orig = Image.open(img_path).convert("RGB")
    img_resized = orig.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
    w, h = img_resized.size

    for cls, prompts in QUERY_PROMPTS.items():
        for prompt in prompts:
            inputs = processor(
                text=[prompt],
                images=img_resized,
                return_tensors="pt"
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items() if isinstance(v, torch.Tensor)}

            with torch.no_grad():
                outputs = model(**inputs)
            results = processor.post_process_object_detection(
                outputs=outputs,
                target_sizes=torch.tensor([[h, w]], device=DEVICE),
                threshold=TEXT_THRESHOLD
            )

            # 빈 결과 예외 처리
            if not results or len(results[0]["boxes"]) == 0:
                csv_records.append({
                    "image_name": img_path.name,
                    "class": cls,
                    "prompt": prompt,
                    "box_count": 0,
                    "scores": ""
                })
                continue

            boxes = results[0]["boxes"]
            scores = results[0]["scores"]

            keep = nms(boxes, scores, IOU_THRESHOLD)
            if len(keep) == 0:
                csv_records.append({
                    "image_name": img_path.name,
                    "class": cls,
                    "prompt": prompt,
                    "box_count": 0,
                    "scores": ""
                })
                continue

            # 시각화
            draw_img = img_resized.copy()
            draw = ImageDraw.Draw(draw_img)
            color = COLOR_MAP.get(cls, (255, 255, 255))
            score_values = []

            for i in keep:
                box = boxes[i]
                score = float(scores[i])
                x1, y1, x2, y2 = box.tolist()
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                txt = f"{cls}: {score:.2f}"
                tx0, ty0, tx1, ty1 = draw.textbbox((x1, y1), txt, font=font)
                draw.rectangle([tx0, ty0, tx1, ty1], fill=color)
                draw.text((x1, y1), txt, fill=(255, 255, 255), font=font)
                score_values.append(f"{score:.4f}")

            # 저장 경로 설정
            safe_prompt = prompt.replace(" ", "_").replace("/", "_")
            subdir = OUTPUT_DIR / img_path.stem / cls
            subdir.mkdir(parents=True, exist_ok=True)
            save_name = f"{img_path.stem}_{cls}_{safe_prompt}.jpg"
            draw_img.save(subdir / save_name)

            # CSV 기록
            csv_records.append({
                "image_name": img_path.name,
                "class": cls,
                "prompt": prompt,
                "box_count": len(keep),
                "scores": ";".join(score_values)
            })

# CSV 저장
df = pd.DataFrame(csv_records)
csv_path = OUTPUT_DIR / "result_prediction_with_multiple_text_stat.csv"
df.to_csv(csv_path, index=False)
print(f"\n✅ CSV saved: {csv_path}")
