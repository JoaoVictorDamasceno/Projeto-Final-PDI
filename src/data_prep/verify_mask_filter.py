"""
Verifica o filtro de área do modo components (MIN_CONTOUR_AREA_PX) em CVC-ClinicDB e
ETIS-Larib. As imagens do CVC anotadas à mão como ruído (cvc_noise_ids, em reference.json)
devem sair com exatamente 1 caixa; as demais divergências são sinalizadas.

Script histórico, da época em que o filtro foi desenhado.

    python src/data_prep/verify_mask_filter.py \
        --cvc-dir data/raw/CVC-ClinicDB \
        --etis-dir data/raw/ETIS-LaribPolypDB \
        --samples-dir data/samples/mask_to_bbox_filtrado
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pacote core da versão nova

from core.boxes import MIN_CONTOUR_AREA_PX, mask_boxes
from core.sources import find_by_stem, list_images, read_binary
from core.samples import save_sample

CVC_NOISE_IDS = json.loads(
    (Path(__file__).resolve().parent / "reference.json").read_text(encoding="utf-8"))["cvc_noise_ids"]


def main():
    parser = argparse.ArgumentParser(description="Verificação do filtro do modo components")
    parser.add_argument("--cvc-dir", required=True)
    parser.add_argument("--etis-dir", required=True)
    parser.add_argument("--samples-dir", default="data/samples/mask_to_bbox_filtrado")
    args = parser.parse_args()

    cvc, etis = Path(args.cvc_dir), Path(args.etis_dir)
    samples_root = Path(args.samples_dir)
    dataset_dirs = {
        "cvcclinicdb": (cvc / "PNG" / "Original", cvc / "PNG" / "Ground Truth"),
        "etislarib": (etis / "images", etis / "masks"),
    }

    if samples_root.exists():  # limpa só esta subpasta, nunca data/samples inteiro
        shutil.rmtree(samples_root)

    items = []
    for dataset, (img_dir, mask_dir) in dataset_dirs.items():
        if not img_dir.exists():
            print(f"[aviso] {dataset}: pasta de imagens não encontrada em {img_dir}")
            continue
        items += [(dataset, mask_dir, p) for p in list_images(img_dir)]

    print(f"MIN_CONTOUR_AREA_PX = {MIN_CONTOUR_AREA_PX} | {len(items)} imagens para analisar")
    counts = {d: {} for d in dataset_dirs}  # dataset -> id da imagem -> nº de caixas
    errors = []

    for n, (dataset, mask_dir, img_path) in enumerate(items, 1):
        mask_path = find_by_stem(mask_dir, img_path)
        binary = read_binary(mask_path) if mask_path else None
        if binary is None:
            errors.append(f"{dataset}/{img_path.stem}")
        else:
            boxes = mask_boxes(binary, "components")
            counts[dataset][img_path.stem] = len(boxes)
            if dataset == "cvcclinicdb" and img_path.stem in CVC_NOISE_IDS:
                save_sample(dataset, img_path.stem, img_path, mask_path, boxes, samples_root)
        sys.stdout.write(f"\rImagens analisadas: {n}/{len(items)}")
        sys.stdout.flush()
    print()

    print("\nResumo por dataset")
    for dataset, per_img in counts.items():
        multi = sum(1 for c in per_img.values() if c > 1)
        print(f"  {dataset}: {len(per_img)} imagens, {sum(per_img.values())} boxes, {multi} com mais de 1 box")
    if errors:
        print(f"\n[aviso] {len(errors)} imagem(ns) sem máscara legível: {errors[:10]}")

    print("\nImagens do CVC anotadas como ruído (esperado: 1 box)")
    problems = 0
    for img_id in CVC_NOISE_IDS:
        n_boxes = counts["cvcclinicdb"].get(img_id)
        if n_boxes is None:
            print(f"  {img_id}: NÃO ENCONTRADA")
        elif n_boxes != 1:
            print(f"  {img_id}: {n_boxes} boxes  <- VERIFICAR")
        else:
            print(f"  {img_id}: 1 box")
            continue
        problems += 1

    print(f"\n{len(CVC_NOISE_IDS) - problems}/{len(CVC_NOISE_IDS)} com 1 box.")
    print(f"Amostras salvas em: {samples_root}")


if __name__ == "__main__":
    main()
