"""
Galeria HTML para revisar visualmente os grupos de frames do ETIS-Larib (groups.json).
As caixas verdes vêm do modo components.

    python src/data_prep/view_etis_sequences.py [--images-dir ...] [--masks-dir ...]
"""

import argparse
import html
import json
import math
import re
import sys
import webbrowser
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pacote core da versão nova

from core.boxes import mask_boxes
from core.split import expand
from core.sources import read_binary

GROUPS = json.loads(
    (Path(__file__).resolve().parent / "groups.json").read_text(encoding="utf-8"))["etislarib"]["groups"]
NOTES = {"21": "única", "52": "única", "60": "individual"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TILE_WIDTH, TILE_HEIGHT, HEADER_HEIGHT = 320, 260, 52


def find_numbered_files(files_dir: Path, kind: str) -> dict[int, Path]:
    files = {}
    for path in sorted(files_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        match = re.search(r"(\d+)$", path.stem)
        if match:
            number = int(match.group(1))
            if number in files:
                print(f"[aviso] mais de um arquivo {kind} para o frame {number}; usando {files[number].name}")
            else:
                files[number] = path
    return files


def components_boxes(mask_path: Path | None) -> list:
    binary = read_binary(mask_path) if mask_path else None
    return mask_boxes(binary, "components") if binary is not None else []


def put_text(sheet, text, origin, scale, color=(255, 255, 255)):
    cv2.putText(sheet, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def make_sheet(group: str, index: int, images: dict[int, Path], masks: dict[int, Path]) -> np.ndarray:
    frames = expand(group)
    columns = min(4, len(frames))
    rows = math.ceil(len(frames) / columns)
    sheet = np.full((HEADER_HEIGHT + rows * TILE_HEIGHT, columns * TILE_WIDTH, 3), 32, np.uint8)
    note = NOTES.get(group, "sequência" if len(frames) > 1 else "individual")
    put_text(sheet, f"Grupo {index + 1}/{len(GROUPS)} | {group} | {note}", (10, 34), 0.7)

    red = (0, 0, 255)
    for position, frame in enumerate(frames):
        x = position % columns * TILE_WIDTH
        y = HEADER_HEIGHT + position // columns * TILE_HEIGHT
        put_text(sheet, f"Frame {frame}", (x + 8, y + 22), 0.6)
        path = images.get(frame)
        image = cv2.imread(str(path)) if path else None
        if image is None:
            put_text(sheet, "imagem não encontrada", (x + 8, y + 65), 0.5, red)
            continue

        mask_path = masks.get(frame)
        boxes = components_boxes(mask_path)
        scale = min((TILE_WIDTH - 12) / image.shape[1], (TILE_HEIGHT - 34) / image.shape[0])
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(image, (round(x1 * scale), round(y1 * scale)),
                          (round(x2 * scale), round(y2 * scale)), (0, 255, 0), 2)
        ix = x + (TILE_WIDTH - size[0]) // 2
        iy = y + 28 + (TILE_HEIGHT - 34 - size[1]) // 2
        sheet[iy:iy + size[1], ix:ix + size[0]] = image
        if not mask_path:
            put_text(sheet, "máscara ausente", (x + 8, y + TILE_HEIGHT - 8), 0.45, red)
        elif not boxes:
            put_text(sheet, "0 caixas após o filtro", (x + 8, y + TILE_HEIGHT - 8), 0.45, red)
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Verificar visualmente grupos de frames ETIS-Larib")
    parser.add_argument("--images-dir", default="data/raw/ETIS-LaribPolypDB/images")
    parser.add_argument("--masks-dir", default="data/raw/ETIS-LaribPolypDB/masks")
    parser.add_argument("--out-dir", default="data/samples/etis_sequence_review")
    args = parser.parse_args()
    images_dir, masks_dir = Path(args.images_dir), Path(args.masks_dir)
    for folder, name in ((images_dir, "imagens"), (masks_dir, "máscaras")):
        if not folder.is_dir():
            raise SystemExit(f"pasta de {name} não encontrada: {folder}")

    images = find_numbered_files(images_dir, "de imagem")
    masks = find_numbered_files(masks_dir, "de máscara")
    expected = {frame for group in GROUPS for frame in expand(group)}
    missing = sorted(expected - images.keys())
    print(f"{len(images)} imagens numeradas encontradas; {len(missing)} frames ausentes.")
    if missing:
        print("Frames ausentes: " + ", ".join(map(str, missing)))
    missing_masks = sorted(expected - masks.keys())
    if missing_masks:
        print("[aviso] máscaras ausentes para os frames: " + ", ".join(map(str, missing_masks)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for index, group in enumerate(GROUPS):
        filename = f"grupo_{index + 1:02d}_{group.replace(',', '_')}.png"
        if not cv2.imwrite(str(out_dir / filename), make_sheet(group, index, images, masks)):
            raise SystemExit(f"não consegui salvar {out_dir / filename}")
        frames = ", ".join(map(str, expand(group)))
        note = NOTES.get(group, "sequência" if len(expand(group)) > 1 else "individual")
        cards.append(
            f'<section><h2>Grupo {index + 1}: {html.escape(group)} ({html.escape(note)})</h2>'
            f'<p>Frames: {html.escape(frames)}</p>'
            f'<img src="{html.escape(filename)}" alt="Grupo {index + 1}: frames {html.escape(frames)}"></section>'
        )

    gallery = """<!doctype html>
<html lang="pt-BR">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Revisão visual das sequências ETIS-Larib</title>
<style>
body{font:16px sans-serif;margin:2rem;background:#f4f4f4;color:#222}
section{background:white;padding:1rem;margin:1rem 0;border-radius:8px}
img{display:block;max-width:100%;height:auto}
h1{margin-bottom:.3rem}h2{font-size:1.2rem}
</style>
<h1>Revisão visual das sequências ETIS-Larib</h1>
<p>Uma folha por grupo. Caixas verdes vêm do modo components (área mínima de 2 px). Frames ou máscaras ausentes aparecem marcados.</p>
""" + "\n".join(cards) + "\n</html>\n"
    index_path = out_dir / "index.html"
    index_path.write_text(gallery, encoding="utf-8")
    print(f"Galeria pronta: {index_path.resolve()}")
    if not webbrowser.open(index_path.resolve().as_uri()):
        print("Abra esse arquivo no navegador para revisar os grupos.")


if __name__ == "__main__":
    main()
