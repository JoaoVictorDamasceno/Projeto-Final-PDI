"""
Valida um dataset gerado por consolidate_dataset.py ou external_dataset.py contra o
seu próprio manifest.json, mais invariantes que valem sempre (labels 1:1, nenhuma imagem
em dois splits, formato YOLO, nenhum grupo em dois splits).

--reference confere também as contagens oficiais da reprodução do artigo (reference.json),
que só existem para o split random com os três datasets internos.

    python src/data_prep/validate_dataset.py --data-dir data/processed/whole-mask_random [--reference]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from core.sources import list_images

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")
NESTED_TOLERANCE = 1e-5  # as coordenadas são gravadas com 6 casas decimais


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, ok: bool, description: str, detail: str = "") -> None:
        print(f"[{'OK   ' if ok else 'FALHA'}] {description}" + (f" — {detail}" if detail and not ok else ""))
        self.failures += not ok


def parse_label(path: Path) -> list[tuple[float, ...]]:
    return [tuple(map(float, line.split())) for line in path.read_text().splitlines() if line.strip()]


def source_of(stem: str, sources: list[str]) -> str | None:
    return next((s for s in sources if stem.startswith(f"{s}_")), None)


def box_problems(box: tuple[float, ...]) -> str | None:
    if len(box) != 5:
        return f"esperava 5 campos, encontrou {len(box)}"
    class_id, cx, cy, bw, bh = box
    if class_id != 0:
        return f"classe {class_id:g} (esperado 0)"
    if not all(0.0 <= v <= 1.0 for v in (cx, cy, bw, bh)):
        return "coordenada fora de [0, 1]"
    if bw <= 0 or bh <= 0:
        return "largura ou altura não positiva"
    return None


def contained_pairs(boxes: list[tuple[float, ...]]) -> list[tuple[int, int]]:
    xyxy = [(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2) for _, cx, cy, bw, bh in boxes]
    tol = NESTED_TOLERANCE
    return [(i, j) for i, a in enumerate(xyxy) for j, b in enumerate(xyxy)
            if i != j and a[0] >= b[0] - tol and a[1] >= b[1] - tol and a[2] <= b[2] + tol and a[3] <= b[3] + tol]


def check_reference(report: Report, manifest: dict, images: dict, images_by_source: Counter,
                    boxes_by_source: Counter, box_count: dict) -> None:
    reference = json.loads((HERE / "reference.json").read_text(encoding="utf-8"))["paper_reproduction"]
    if manifest["split"] != "random" or set(manifest["sources"]) != set(reference["images"]["sources"]):
        raise SystemExit("--reference só vale para split random com HyperKvasir, CVC-ClinicDB e ETIS-Larib")

    strategy = manifest["boxes"]
    total = sum(len(v) for v in images.values())
    report.check(total == reference["images"]["total"], f"[ref] total de imagens = {reference['images']['total']}",
                 f"encontrado {total}")
    for split, expected in reference["images"]["splits"].items():
        report.check(len(images[split]) == expected, f"[ref] {split}: {expected} imagens",
                     f"encontrado {len(images[split])}")
    for source, expected in reference["images"]["sources"].items():
        report.check(images_by_source[source] == expected, f"[ref] {source}: {expected} imagens",
                     f"encontrado {images_by_source[source]}")
    for source, expected in reference["boxes"][strategy].items():
        report.check(boxes_by_source[source] == expected, f"[ref] {source}: {expected} caixas",
                     f"encontrado {boxes_by_source[source]}")

    # sem o filtro de contenção (whole-mask), cada imagem de ruído volta a ter a caixa de ruído (+1)
    extra = 1 if strategy == "whole-mask" else 0
    wrong = [f"{img_id}: esperado {n + extra}, encontrado {box_count.get(f'hyperkvasir_{img_id}')}"
             for img_id, n in reference["hyperkvasir_noise_boxes"].items()
             if box_count.get(f"hyperkvasir_{img_id}") != n + extra]
    report.check(not wrong, f"[ref] imagens de ruído do HyperKvasir com as caixas esperadas ({strategy})",
                 f"{len(wrong)} divergência(s), ex.: {wrong[:3]}")


def main():
    parser = argparse.ArgumentParser(description="Validação do dataset consolidado")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()

    root = Path(args.data_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"manifest.json não encontrado em {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources, counts = manifest["sources"], manifest["counts"]

    report = Report()
    print(f"=== boxes: {manifest['boxes']} | split: {manifest['split']} ===")

    images = {s: {p.stem: p for p in list_images(root / "images" / s)} for s in SPLITS}
    labels = {s: {p.stem: p for p in sorted((root / "labels" / s).glob("*.txt"))} for s in SPLITS}

    # ---- imagens
    for split in SPLITS:
        expected = counts["splits"][split]["images"]
        report.check(len(images[split]) == expected, f"{split}: {expected} imagens",
                     f"encontrado {len(images[split])}")

    images_by_source = Counter(source_of(stem, sources) for s in SPLITS for stem in images[s])
    for source in sources:
        expected = counts["sources"][source]["images"]
        report.check(images_by_source[source] == expected, f"{source}: {expected} imagens",
                     f"encontrado {images_by_source[source]}")
    report.check(images_by_source[None] == 0, "todas as imagens pertencem a uma fonte do manifesto",
                 f"{images_by_source[None]} sem fonte conhecida")

    for split in SPLITS:
        without_label = sorted(set(images[split]) - set(labels[split]))
        without_image = sorted(set(labels[split]) - set(images[split]))
        report.check(not without_label and not without_image, f"{split}: imagens e labels em correspondência 1:1",
                     f"{len(without_label)} imagem(ns) sem label ({without_label[:3]}), "
                     f"{len(without_image)} label(s) sem imagem ({without_image[:3]})")

    overlaps = [(a, b, stem) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]
                for stem in sorted(set(images[a]) & set(images[b]))]
    report.check(not overlaps, "nenhuma imagem em mais de um split",
                 f"{len(overlaps)} repetida(s), ex.: {overlaps[:3]}")

    unreadable = [f"{s}/{stem}" for s in SPLITS for stem, path in images[s].items()
                  if cv2.imread(str(path)) is None]
    report.check(not unreadable, "todas as imagens legíveis", f"{len(unreadable)} ilegível(is), ex.: {unreadable[:3]}")

    # ---- caixas
    boxes_by_source, boxes_by_split = Counter(), Counter()
    box_count, bad_format, nested = {}, [], []
    for split in SPLITS:
        for stem, label_path in labels[split].items():
            boxes = parse_label(label_path)
            box_count[stem] = len(boxes)
            boxes_by_source[source_of(stem, sources)] += len(boxes)
            boxes_by_split[split] += len(boxes)

            problems = [(i, p) for i, box in enumerate(boxes) if (p := box_problems(box))]
            bad_format += [f"{split}/{stem} box {i}: {p}" for i, p in problems]
            if not problems and source_of(stem, sources) in manifest["contained_filtered"]:
                nested += [f"{split}/{stem}: box {i} dentro da box {j}" for i, j in contained_pairs(boxes)]

    for split in SPLITS:
        expected = counts["splits"][split]["boxes"]
        report.check(boxes_by_split[split] == expected, f"{split}: {expected} caixas",
                     f"encontrado {boxes_by_split[split]}")
    for source in sources:
        expected = counts["sources"][source]["boxes"]
        report.check(boxes_by_source[source] == expected, f"{source}: {expected} caixas",
                     f"encontrado {boxes_by_source[source]}")
    report.check(not bad_format, "todas as caixas em formato YOLO válido",
                 f"{len(bad_format)} problema(s), ex.: {bad_format[:3]}")

    if manifest["contained_filtered"]:
        report.check(not nested, f"{', '.join(manifest['contained_filtered'])}: nenhuma caixa 100% dentro de outra",
                     f"{len(nested)} caso(s), ex.: {nested[:3]}")

    allowed = (0, 1) if manifest.get("keep_empty") else (1,)
    for source in manifest["single_box_sources"]:
        wrong = [f"{stem}: {n}" for stem, n in box_count.items()
                 if source_of(stem, sources) == source and n not in allowed]
        report.check(not wrong, f"{source}: exatamente 1 caixa por imagem",
                     f"{len(wrong)} imagem(ns), ex.: {wrong[:3]}")

    # ---- grupos
    groups = manifest.get("groups")
    if groups is not None:
        split_of = {stem: split for split in SPLITS for stem in images[split]}
        splits_by_group = defaultdict(set)
        for stem, split in split_of.items():
            splits_by_group[groups.get(stem)].add(split)
        leaking = [g for g, found in splits_by_group.items() if len(found) > 1]
        report.check(None not in splits_by_group, "toda imagem tem grupo no manifesto")
        report.check(not leaking, "nenhum grupo dividido entre splits", f"{len(leaking)} grupo(s), ex.: {leaking[:3]}")

    report.check((root / "data.yaml").exists(), "data.yaml presente")

    if args.reference:
        check_reference(report, manifest, images, images_by_source, boxes_by_source, box_count)

    print("\nContagem observada")
    for source in sources:
        print(f"  {source}: {images_by_source[source]} imagens, {boxes_by_source[source]} caixas")
    for split in SPLITS:
        print(f"  {split}: {len(images[split])} imagens, {boxes_by_split[split]} caixas")

    print()
    if report.failures:
        print(f"{report.failures} verificação(ões) falharam.")
        sys.exit(1)
    print("Dataset válido.")


if __name__ == "__main__":
    main()
