import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .boxes import YoloBox, drop_contained, mask_boxes, to_yolo_boxes

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".bmp"}
BINARY_THRESHOLD = 127
BKAI_COLOR_THRESHOLD = 100
BKAI_MIN_COMPONENT_PX = 30
MAX_WARNINGS = 10

# usados no manifesto, para o validate saber o que checar sem conhecer os datasets
MASK_SOURCES = {"cvcclinicdb", "etislarib", "bkai"}
CONTAINED_FILTER_SOURCES = {"hyperkvasir"}


def list_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def find_by_stem(directory: Path, image: Path) -> Path | None:
    same_name = directory / image.name
    if same_name.exists():
        return same_name
    # a extensão da máscara pode diferir da imagem (ex.: .png vs .tif)
    candidates = sorted(directory.glob(f"{image.stem}.*"))
    return candidates[0] if candidates else None


def require(*paths: Path) -> None:
    for path in paths:
        if not path.exists():
            raise SystemExit(f"não encontrei {path}")


def read_binary(path) -> np.ndarray | None:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    _, binary = cv2.threshold(mask, BINARY_THRESHOLD, 255, cv2.THRESH_BINARY)
    return binary


def read_bkai(path) -> np.ndarray | None:
    # Máscara colorida: pólipo = vermelho ou verde aceso. O JPEG espalha ruído de
    # cor pela imagem, então componentes menores que BKAI_MIN_COMPONENT_PX saem.
    img = cv2.imread(str(path))
    if img is None:
        return None
    polyp = ((img[..., 1] > BKAI_COLOR_THRESHOLD) | (img[..., 2] > BKAI_COLOR_THRESHOLD)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(polyp, connectivity=8)
    clean = np.zeros_like(polyp)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= BKAI_MIN_COMPONENT_PX:
            clean[labels == i] = 255
    return clean


@dataclass(frozen=True)
class Sample:
    image_path: Path
    boxes: list[YoloBox]
    source: str


@dataclass
class Collected:
    samples: list[Sample] = field(default_factory=list)
    analyzed: int = 0
    warnings: list[str] = field(default_factory=list)
    contained_removed: dict[str, int] = field(default_factory=dict)  # id da imagem -> caixas removidas


def print_collection(collected: dict[str, Collected]) -> None:
    for name, result in collected.items():
        n_boxes = sum(len(s.boxes) for s in result.samples)
        print(f"{name}: {result.analyzed} analisadas, {len(result.samples)} no dataset, {n_boxes} bboxes")
        if result.contained_removed:
            print(f"  {sum(result.contained_removed.values())} bbox(es) contida(s) em outra removida(s) "
                  f"em {len(result.contained_removed)} imagem(ns)")
        for warning in result.warnings[:MAX_WARNINGS]:
            print(f"  [aviso] {warning}")
        if len(result.warnings) > MAX_WARNINGS:
            print(f"  ... e mais {len(result.warnings) - MAX_WARNINGS} aviso(s)")


def hyperkvasir(root: Path, boxes: str) -> Collected:
    img_dir, json_path = root / "images", root / "bounding-boxes.json"
    require(img_dir, json_path)
    annotations = json.loads(json_path.read_text(encoding="utf-8"))

    result = Collected()
    for img_path in list_images(img_dir):
        img = cv2.imread(str(img_path))
        if img is None:
            result.warnings.append(f"não consegui abrir {img_path.name}")
            continue
        result.analyzed += 1
        h, w = img.shape[:2]

        entries = (annotations.get(img_path.stem) or {}).get("bbox") or []
        pixel_boxes = [(b["xmin"], b["ymin"], b["xmax"], b["ymax"])
                       for b in entries if b.get("label") == "polyp"]
        if boxes == "components":
            pixel_boxes, dropped = drop_contained(pixel_boxes)
            if dropped:
                result.contained_removed[img_path.stem] = len(dropped)

        yolo, invalid = to_yolo_boxes(pixel_boxes, w, h)
        result.warnings += [f"{img_path.stem}: bbox inválida descartada {b}" for b in invalid]
        if yolo:
            result.samples.append(Sample(img_path, yolo, "hyperkvasir"))
    return result


def from_masks(source: str, root: Path, img_folder: str, mask_folder: str, boxes: str) -> Collected:
    img_dir, mask_dir = root / img_folder, root / mask_folder
    require(img_dir, mask_dir)

    result = Collected()
    for img_path in list_images(img_dir):
        mask_path = find_by_stem(mask_dir, img_path)
        if mask_path is None:
            result.warnings.append(f"máscara não encontrada para {img_path.name}")
            continue
        result.analyzed += 1
        binary = read_binary(mask_path)
        if binary is None:
            result.warnings.append(f"máscara ilegível: {mask_path.name}")
            continue

        h, w = binary.shape[:2]
        yolo, invalid = to_yolo_boxes(mask_boxes(binary, boxes), w, h)
        result.warnings += [f"{mask_path.name}: bbox inválida descartada {b}" for b in invalid]
        if yolo:
            result.samples.append(Sample(img_path, yolo, source))
    return result


def cvc_clinicdb(root: Path, boxes: str) -> Collected:
    return from_masks("cvcclinicdb", root, "PNG/Original", "PNG/Ground Truth", boxes)


def etis_larib(root: Path, boxes: str) -> Collected:
    return from_masks("etislarib", root, "images", "masks", boxes)


def bkai_neopolyp(root: Path, boxes: str, keep_empty: bool = False) -> Collected:
    # Só a pasta train tem gabarito (train_gt); a pasta test do BKAI não tem.
    img_dir, mask_dir = root / "train", root / "train_gt"
    require(img_dir, mask_dir)
    masks = {p.stem: p for p in mask_dir.glob("*")}

    result = Collected()
    for img_path in list_images(img_dir):
        mask_path = masks.get(img_path.stem)
        if mask_path is None:
            result.warnings.append(f"máscara não encontrada para {img_path.name}")
            continue
        binary = read_bkai(mask_path)
        img = cv2.imread(str(img_path))
        if binary is None or img is None:
            result.warnings.append(f"imagem ou máscara ilegível: {img_path.name}")
            continue
        h, w = img.shape[:2]
        if binary.shape != (h, w):
            result.warnings.append(f"{img_path.name}: máscara com tamanho diferente da imagem, pulada")
            continue
        result.analyzed += 1

        yolo, invalid = to_yolo_boxes(mask_boxes(binary, boxes), w, h)
        result.warnings += [f"{img_path.name}: bbox inválida descartada {b}" for b in invalid]
        if yolo or keep_empty:
            result.samples.append(Sample(img_path, yolo, "bkai"))
    return result


INTERNAL = {"hyperkvasir": hyperkvasir, "cvcclinicdb": cvc_clinicdb, "etislarib": etis_larib}
EXTERNAL = {"bkai": bkai_neopolyp}
