"""
Inventário bruto de bboxes nos três datasets crus, sem filtro de área nem de label.
Gera um log por dataset (todas as imagens com o número de caixas) e, para as imagens com
mais de uma caixa, uma pasta de amostra com original, máscara e caixas coloridas.

Script histórico: foi ele que mostrou onde as máscaras tinham mais de um contorno, o que
levou ao modo components.

    python src/data_prep/scan_multibox_sources.py \
        --hyperkvasir-dir data/raw/HyperKvasir \
        --cvc-dir data/raw/CVC-ClinicDB \
        --etis-dir data/raw/ETIS-LaribPolypDB \
        --out-logs-dir results/audit \
        --samples-dir data/samples/inventario_bruto
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pacote core da versão nova

from core.sources import find_by_stem, list_images, read_binary
from core.samples import save_sample


def raw_boxes_from_mask(mask_path: Path) -> list | None:
    binary = read_binary(mask_path)
    if binary is None:
        return None
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(x, y, x + w, y + h) for x, y, w, h in map(cv2.boundingRect, contours)]


def raw_boxes_from_json(entry: dict | None) -> list:
    if not entry or not entry.get("bbox"):
        return []
    return [(int(b["xmin"]), int(b["ymin"]), int(b["xmax"]), int(b["ymax"])) for b in entry["bbox"]]


def write_log(out_path: Path, title: str, counts: list[tuple[str, int]], errors: list[tuple[str, str]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_multi = sum(1 for _, n in counts if n > 1)
    lines = [
        "=" * 70,
        f"INVENTÁRIO BRUTO DE BBOXES — {title}",
        "=" * 70,
        f"\nTotal de imagens verificadas: {len(counts)}",
        f"  sem nenhuma bbox: {sum(1 for _, n in counts if n == 0)}",
        f"  com exatamente 1 bbox: {sum(1 for _, n in counts if n == 1)}",
        f"  com mais de 1 bbox (foram para samples/): {n_multi}",
    ]
    if errors:
        lines.append(f"\nImagens não verificadas (erro): {len(errors)}")
        lines += [f"  {img_id}: {reason}" for img_id, reason in errors]
    lines += ["\n" + "-" * 70, "DETALHE POR IMAGEM (todas, ordenadas por nome)", "-" * 70]
    for img_id, n in sorted(counts):
        lines.append(f"  {img_id}: {n} caixa(s)" + ("  <- MAIS DE 1 PÓLIPO" if n > 1 else ""))
    out_path.write_text("\n".join(lines), encoding="utf-8")


def process_hyperkvasir(root: Path, samples_root: Path, out_log: Path) -> None:
    img_dir, mask_dir = root / "images", root / "masks"
    annotations = json.loads((root / "bounding-boxes.json").read_text(encoding="utf-8"))

    counts = []
    for img_path in list_images(img_dir):
        boxes = raw_boxes_from_json(annotations.get(img_path.stem))
        counts.append((img_path.stem, len(boxes)))
        if len(boxes) > 1:
            save_sample("hyperkvasir", img_path.stem, img_path, find_by_stem(mask_dir, img_path), boxes, samples_root)

    write_log(out_log, "HYPERKVASIR (fonte: bounding-boxes.json)", counts, [])
    print(f"hyperkvasir: {len(counts)} imagens, {sum(1 for _, n in counts if n > 1)} com >1 bbox")


def process_mask_based(dataset: str, img_dir: Path, mask_dir: Path, samples_root: Path, out_log: Path) -> None:
    counts, errors = [], []
    for img_path in list_images(img_dir):
        mask_path = find_by_stem(mask_dir, img_path)
        if mask_path is None:
            errors.append((img_path.stem, "máscara não encontrada"))
            continue
        boxes = raw_boxes_from_mask(mask_path)
        if boxes is None:
            errors.append((img_path.stem, "máscara ilegível"))
            continue
        counts.append((img_path.stem, len(boxes)))
        if len(boxes) > 1:
            save_sample(dataset, img_path.stem, img_path, mask_path, boxes, samples_root)

    write_log(out_log, f"{dataset.upper()} (fonte: máscara bruta, sem filtro de área)", counts, errors)
    print(f"{dataset}: {len(counts)} imagens, {sum(1 for _, n in counts if n > 1)} com >1 bbox")


def main():
    parser = argparse.ArgumentParser(description="Inventário bruto de bboxes nos datasets crus")
    parser.add_argument("--hyperkvasir-dir", required=True)
    parser.add_argument("--cvc-dir", required=True)
    parser.add_argument("--etis-dir", required=True)
    parser.add_argument("--out-logs-dir", required=True)
    parser.add_argument("--samples-dir", required=True)
    args = parser.parse_args()

    cvc, etis = Path(args.cvc_dir), Path(args.etis_dir)
    logs, samples_root = Path(args.out_logs_dir), Path(args.samples_dir)

    if samples_root.exists():  # não misturar execuções
        shutil.rmtree(samples_root)

    process_hyperkvasir(Path(args.hyperkvasir_dir), samples_root, logs / "hyperkvasir_log.txt")
    process_mask_based("cvcclinicdb", cvc / "PNG" / "Original", cvc / "PNG" / "Ground Truth",
                       samples_root, logs / "cvcclinicdb_log.txt")
    process_mask_based("etislarib", etis / "images", etis / "masks", samples_root, logs / "etislarib_log.txt")
    print(f"\nLogs em: {logs}\nAmostras (imagens com >1 bbox) em: {samples_root}")


if __name__ == "__main__":
    main()
