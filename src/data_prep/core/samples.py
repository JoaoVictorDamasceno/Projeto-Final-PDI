import colorsys
import shutil
from pathlib import Path

import cv2


def distinct_colors(n: int) -> list[tuple[int, int, int]]:
    colors = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb(i / max(n, 1), 0.85, 1.0)
        colors.append((int(b * 255), int(g * 255), int(r * 255)))  # BGR para o OpenCV
    return colors


def draw_boxes_multicolor(img, boxes):
    out = img.copy()
    for i, ((x1, y1, x2, y2), color) in enumerate(zip(boxes, distinct_colors(len(boxes)))):
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, str(i), (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out


def save_sample(dataset: str, img_id: str, img_path: Path, mask_path: Path | None,
                boxes: list, samples_root: Path) -> None:
    sample_dir = samples_root / dataset / img_id
    sample_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(img_path, sample_dir / f"01_original{img_path.suffix.lower()}")
    if mask_path is not None:
        shutil.copy2(mask_path, sample_dir / f"02_mask{mask_path.suffix.lower()}")

    img = cv2.imread(str(img_path))
    if img is not None:
        cv2.imwrite(str(sample_dir / "03_boxes.png"), draw_boxes_multicolor(img, boxes))
