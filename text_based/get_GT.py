import os
from PIL import Image, ImageDraw, ImageFont, ExifTags
from collections import defaultdict

# 설정
IMAGE_DIR = "dataset/images"
LABEL_DIR = "dataset/labels"
OUTPUT_DIR = "dataset/resized_GT"
TARGET_SIZE = 768

CLASS_NAMES = {
    0: "Tomb",
    1: "Tree",
    2: "Greenhouse",
    3: "Building",
    4: "Field",
    5: "Container"
}

COLOR_MAP = {
    "Tomb":       (0,   0, 255),
    "Tree":       (0, 255,   0),
    "Greenhouse": (255, 0,   0),
    "Building":   (0, 255, 255),
    "Field":      (255, 0, 255),
    "Container":  (255, 255,   0),
}

font = ImageFont.load_default()


def load_image_with_correct_orientation(image_path):
    image = Image.open(image_path)

    # EXIF Orientation 처리
    try:
        exif = image._getexif()
        if exif is not None:
            orientation_tag = next(
                k for k, v in ExifTags.TAGS.items() if v == 'Orientation'
            )
            orientation = exif.get(orientation_tag, None)

            if orientation == 3:
                image = image.rotate(180, expand=True)
            elif orientation == 6:
                image = image.rotate(270, expand=True)
            elif orientation == 8:
                image = image.rotate(90, expand=True)
    except Exception as e:
        pass  # EXIF 정보 없으면 무시

    return image.convert("RGB")


def process_image(image_path, label_path, output_path):
    # image = Image.open(image_path).convert("RGB")
    image = load_image_with_correct_orientation(image_path)

    image_resized = image.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
    draw = ImageDraw.Draw(image_resized)

    class_counter = defaultdict(int)

    if not os.path.exists(label_path):
        print(f"⚠️ Label not found: {label_path}")
        return

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue  # 잘못된 라벨은 무시

        class_id = int(parts[0])
        x_center, y_center, width, height = map(float, parts[1:])

        x_center *= TARGET_SIZE
        y_center *= TARGET_SIZE
        width *= TARGET_SIZE
        height *= TARGET_SIZE

        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2

        label = CLASS_NAMES.get(class_id, str(class_id))
        color = COLOR_MAP.get(label, (255, 255, 255))

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        # draw.text((x1 + 2, y1 + 2), label, fill=color)

        txt = label  # 점수(score)는 없으므로 생략
        text_bbox = draw.textbbox((x1, y1), txt, font=font)
        draw.rectangle(text_bbox, fill=color)
        draw.text((x1, y1), txt, fill=(255, 255, 255), font=font)

        class_counter[label] += 1

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image_resized.save(output_path)
    print(f"✅ Saved: {output_path}")

    # 클래스 통계 출력
    base_name = os.path.basename(image_path)
    if class_counter:
        print(f"▶ {base_name}: {dict(class_counter)}")
    else:
        print(f"▶ {base_name}: No objects found.")

def batch_process_all_images():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for filename in os.listdir(IMAGE_DIR):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(IMAGE_DIR, filename)
        label_path = os.path.join(LABEL_DIR, os.path.splitext(filename)[0] + ".txt")
        output_path = os.path.join(OUTPUT_DIR, os.path.splitext(filename)[0] + "_resized_GT.jpg")

        process_image(image_path, label_path, output_path)

if __name__ == "__main__":
    batch_process_all_images()
