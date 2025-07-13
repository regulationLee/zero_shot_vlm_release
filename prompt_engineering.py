import os
import json
from pathlib import Path

import torch
from torchvision.ops import nms
from transformers import Owlv2Processor, Owlv2ForObjectDetection
from PIL import Image, ImageDraw, ImageFont

IMAGE_DIR   = Path("dataset/img")
OUTPUT_DIR  = Path("results/prediction_with_multiple_text")

TARGET_SIZE    = 768
TEXT_THRESHOLD = 0.3
IOU_THRESHOLD  = 0.5

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f'Device: {DEVICE}')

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
    "Tomb": (0, 0, 255), "Tree": (0, 255, 0), "Greenhouse": (255, 0, 0),
    "Building": (0, 255, 255), "Field": (255, 0, 255), "Container": (255, 255, 0)
}

processor = Owlv2Processor.from_pretrained(
    "google/owlv2-large-patch14-ensemble", image_size=TARGET_SIZE
)
model = Owlv2ForObjectDetection.from_pretrained(
    "google/owlv2-large-patch14-ensemble"
).to(DEVICE).eval()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
font = ImageFont.load_default()

for img_path in IMAGE_DIR.glob("*"):
    if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    print(f"\n▶ Processing {img_path.name} …")
    orig = Image.open(img_path).convert("RGB")
    img_resized = orig.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
    w, h = img_resized.size

    for cls, prompts in QUERY_PROMPTS.items():
        for i, prompt in enumerate(prompts):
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
            )[0]

            if not results['boxes']:
                continue

            draw = ImageDraw.Draw(img_resized.copy())
            record = []

            for box, score in zip(results["boxes"], results["scores"]):
                x1, y1, x2, y2 = box.tolist()
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                color = COLOR_MAP.get(cls, (255, 255, 255))

                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                txt = f"{cls}: {score:.2f}"
                tx0, ty0, tx1, ty1 = draw.textbbox((x1, y1), txt, font=font)
                draw.rectangle([tx0, ty0, tx1, ty1], fill=color)
                draw.text((x1, y1), txt, fill=(255, 255, 255), font=font)

                record.append({
                    "label": cls,
                    "score": float(score),
                    "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
                })

            # 저장 경로 구성: 이미지이름-클래스-프롬프트
            prompt_slug = prompt.replace(" ", "_").replace("/", "_")[:50]
            save_subdir = OUTPUT_DIR / f"{img_path.stem}-{cls}-{prompt_slug}"
            save_subdir.mkdir(parents=True, exist_ok=True)

            save_path_img = save_subdir / f"{cls}_{prompt_slug}_{img_path.name}"
            save_path_json = save_subdir / f"{cls}_{prompt_slug}_{img_path.stem}.json"

            img_resized.save(save_path_img)
            with open(save_path_json, "w", encoding="utf-8") as fp:
                json.dump(record, fp, ensure_ascii=False, indent=2)

            print(f"  [OK] Saved → {save_path_img.name}, {save_path_json.name}")
