"""
Validação do dataset consolidado (saída do consolidate_dataset.py), contra a
contagem oficial de cada modo.

Verifica, no diretório processado:
    - o modo gravado no dataset (mode.txt) bate com a flag passada
    - total de imagens (1808), por split (1446/181/181) e por fonte
      (HyperKvasir 1000, CVC-ClinicDB 612, ETIS-Larib 196)
    - total de caixas e por fonte, conforme o modo:
          projeto : 1917 (1063 / 646 / 208)
          baseline: 1879 (1071 / 612 / 196)
    - correspondência 1:1 entre imagens e labels em cada split
    - nenhuma imagem repetida em dois splits
    - todas as imagens legíveis
    - caixas no formato YOLO (classe 0, coordenadas em [0, 1], área positiva)
    - projeto : HyperKvasir sem nenhuma caixa 100% dentro de outra
    - baseline: CVC e ETIS com exatamente 1 caixa por imagem
    - imagens do HyperKvasir marcadas como ruído com o nº de caixas esperado no modo
    - existência do data.yaml

Split random (padrão, ou sem split_info.json): contagens exatas, como acima.

Split group (split_info.json do consolidate): as contagens exatas não valem. Em vez delas,
    - total, imagens e caixas por fonte = oficial menos o que o ETIS descartou (buffer)
    - val e teste dentro de --split-tolerance (fração do total) de 181 imagens
    - manifesto (split_manifest.csv) bate com as pastas
    - nenhum grupo em dois splits (manifesto)
    - conferência independente do manifesto, lendo só as pastas:
        ETIS        nenhum bloco de ids em dois splits; nenhuma imagem de treino a até
                    `etis_buffer` ids de val/teste
        HyperKvasir nenhuma imagem de val/teste com pHash a <= limiar de uma de treino
        CVC         nenhuma sequência em dois splits (só com --cvc-metadata)

Sai com código 1 se qualquer verificação falhar.

Uso:
    python src/data_prep/validate_dataset.py --data-dir data/processed/projeto
    python src/data_prep/validate_dataset.py --data-dir data/processed/baseline --baseline
    python src/data_prep/validate_dataset.py --data-dir data/processed/baseline_group_s1 \
        --baseline --cvc-metadata data/raw/CVC-ClinicDB/metadata.csv
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from consolidate_dataset import (DISCARDED, IMAGE_EXTENSIONS, MODE_MARKER, SPLIT_INFO,
                                 SPLIT_MANIFEST, phash_of, read_cvc_sequences)

SPLITS = ("train", "val", "test")
EXPECTED_SPLIT_COUNTS = {"train": 1446, "val": 181, "test": 181}

EXPECTED_IMAGES_BY_SOURCE = {"hyperkvasir": 1000, "cvcclinicdb": 612, "etislarib": 196}
EXPECTED_TOTAL_IMAGES = sum(EXPECTED_IMAGES_BY_SOURCE.values())

# imagens do HyperKvasir marcadas na revisão manual como ruído -> nº de pólipos
# reais (modo projeto, depois que a box de ruído contida em outra é removida).
HYPERKVASIR_NOISE_EXPECTED_BOXES = {
    "101a484a-5a31-493d-97a9-3ec5650c8bb1": 1,
    "73d8b58d-6320-43c6-8bec-3ed3e37f9269": 1,
    "74138051-ac26-41c5-9bb9-c174f97c8434": 1,
    "7e340833-b661-4357-a099-b8cd65c5e3f5": 1,
    "8ea26706-d1f2-441c-93d1-0504fea75f06": 1,
    "90d30949-a733-4e0e-8fdc-b8687e8548ad": 2,  # 3 boxes no JSON: 2 pólipos reais + 1 ruído
    "dc094129-83d2-4f78-a0d0-30fa97012255": 1,
    "fff2bc86-e6ad-4ce5-989a-ab63a1c096b3": 1,
}
# baseline: sem o filtro de contenção, cada uma dessas imagens volta a ter a box de ruído (+1)
BASELINE_NOISE_EXPECTED_BOXES = {k: v + 1 for k, v in HYPERKVASIR_NOISE_EXPECTED_BOXES.items()}

# Contagem oficial por modo. Origem de cada número:
#   projeto
#     HyperKvasir  1071 boxes no JSON - 8 contidas em outra (ruído) = 1063
#     CVC-ClinicDB  670 contornos na máscara - 24 de ruído (mask_to_bbox) = 646
#     ETIS-Larib    208 contornos na máscara, nenhum removido
#   baseline
#     HyperKvasir  1071 boxes do JSON, sem filtro
#     CVC / ETIS   1 caixa por imagem (extremos da máscara inteira): 612 e 196
MODES = {
    "projeto": {
        "boxes": {"hyperkvasir": 1063, "cvcclinicdb": 646, "etislarib": 208},
        "noise": HYPERKVASIR_NOISE_EXPECTED_BOXES,
        "check_nested": True,
        "one_box_sources": (),
    },
    "baseline": {
        "boxes": {"hyperkvasir": 1071, "cvcclinicdb": 612, "etislarib": 196},
        "noise": BASELINE_NOISE_EXPECTED_BOXES,
        "check_nested": False,
        "one_box_sources": ("cvcclinicdb", "etislarib"),
    },
}

NESTED_TOLERANCE = 1e-5  # as coordenadas são gravadas com 6 casas decimais
DEFAULT_SPLIT_TOLERANCE = 0.02  # group: desvio máximo de val/teste, como fração do total


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, ok: bool, description: str, detail: str = "") -> None:
        status = "OK   " if ok else "FALHA"
        suffix = f" — {detail}" if detail and not ok else ""
        print(f"[{status}] {description}{suffix}")
        if not ok:
            self.failures += 1


def list_images(images_dir: Path) -> dict[str, Path]:
    return {
        p.stem: p for p in sorted(images_dir.glob("*"))
        if p.suffix.lower() in IMAGE_EXTENSIONS
    }


def list_labels(labels_dir: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(labels_dir.glob("*.txt"))}


def parse_label(label_path: Path) -> list[tuple[float, ...]]:
    lines = [l for l in label_path.read_text().splitlines() if l.strip()]
    return [tuple(map(float, l.split())) for l in lines]


def source_of(stem: str) -> str:
    # os arquivos do consolidate se chamam <fonte>_<id original>
    return stem.split("_", 1)[0]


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
    # pares (i, j) em que a box i está 100% dentro da box j (com tolerância de arredondamento)
    xyxy = [(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2) for _, cx, cy, bw, bh in boxes]
    tol = NESTED_TOLERANCE
    pairs = []
    for i, a in enumerate(xyxy):
        for j, b in enumerate(xyxy):
            if i != j and (a[0] >= b[0] - tol and a[1] >= b[1] - tol
                           and a[2] <= b[2] + tol and a[3] <= b[3] + tol):
                pairs.append((i, j))
    return pairs


def frame_of(stem: str) -> int:
    return int(stem.split("_", 1)[1])


def check_group_split(report: Report, root: Path, info: dict, images: dict[str, dict[str, Path]],
                      cvc_metadata: Path | None) -> None:
    params = info["params"]
    print("\nChecagens do split por grupo")

    # ---- manifesto contra as pastas
    manifest_path = root / SPLIT_MANIFEST
    report.check(manifest_path.exists(), f"{SPLIT_MANIFEST} presente")
    rows = []
    if manifest_path.exists():
        with open(manifest_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    on_disk = {(path.name, split) for split in SPLITS for path in images[split].values()}
    in_manifest = {(r["imagem"], r["split"]) for r in rows if r["split"] != DISCARDED}
    report.check(on_disk == in_manifest, "manifesto idêntico ao conteúdo das pastas",
                 f"só nas pastas: {sorted(on_disk - in_manifest)[:3]}; "
                 f"só no manifesto: {sorted(in_manifest - on_disk)[:3]}")
    n_discarded = sum(1 for r in rows if r["split"] == DISCARDED)
    report.check(n_discarded == info["discarded_images"],
                 f"descartadas no manifesto = {info['discarded_images']}", f"encontrado {n_discarded}")

    # ---- nenhum grupo em dois splits (pelo manifesto)
    group_splits = defaultdict(set)
    for r in rows:
        if r["split"] != DISCARDED and r["grupo"] != "n/d":
            group_splits[r["grupo"]].add(r["split"])
    crossing = sorted(g for g, v in group_splits.items() if len(v) > 1)
    report.check(not crossing, "nenhum grupo em mais de um split (manifesto)",
                 f"{len(crossing)} grupo(s), ex.: {crossing[:3]}")

    # ---- ETIS: blocos e buffer, só a partir dos nomes dos arquivos
    block, buffer = params["etis_block_size"], params["etis_buffer"]
    etis = {s: [frame_of(stem) for stem in images[s] if source_of(stem) == "etislarib"] for s in SPLITS}
    block_splits = defaultdict(set)
    for s in SPLITS:
        for n in etis[s]:
            block_splits[n // block].add(s)
    split_blocks = sorted(b for b, v in block_splits.items() if len(v) > 1)
    report.check(not split_blocks, f"ETIS: nenhum bloco de {block} ids em mais de um split",
                 f"{len(split_blocks)} bloco(s), ex.: {split_blocks[:3]}")
    held_out = etis["val"] + etis["test"]
    too_close = sorted(n for n in etis["train"] if any(abs(n - h) <= buffer for h in held_out))
    report.check(not too_close, f"ETIS: nenhum treino a até {buffer} ids de val/teste",
                 f"{len(too_close)} imagem(ns), ex.: {too_close[:5]}")

    # ---- HyperKvasir: pHash independente do manifesto
    threshold = params["phash_threshold"]
    hk = {s: {stem: phash_of(path) for stem, path in images[s].items() if source_of(stem) == "hyperkvasir"}
          for s in SPLITS}
    train_hashes = list(hk["train"].values())
    close = []
    for s in ("val", "test"):
        for stem, h in hk[s].items():
            if any((h ^ t).bit_count() <= threshold for t in train_hashes):
                close.append(f"{s}/{stem}")
    report.check(not close, f"HyperKvasir: nenhuma imagem de val/teste com pHash <= {threshold} de uma de treino",
                 f"{len(close)} imagem(ns), ex.: {close[:3]}")

    # ---- CVC: sequência, só com o metadata
    if cvc_metadata is None:
        print("[aviso] CVC: conferência independente de sequência pulada (use --cvc-metadata)")
        return
    seq = read_cvc_sequences(cvc_metadata)
    seq_splits = defaultdict(set)
    unknown = []
    for s in SPLITS:
        for stem in images[s]:
            if source_of(stem) == "cvcclinicdb":
                frame = frame_of(stem)
                if frame in seq:
                    seq_splits[seq[frame]].add(s)
                else:
                    unknown.append(stem)
    crossing = sorted(k for k, v in seq_splits.items() if len(v) > 1)
    report.check(not crossing and not unknown, "CVC: nenhuma sequência em mais de um split (metadata.csv)",
                 f"sequências divididas: {crossing[:3]}; frames fora do metadata: {unknown[:3]}")


def main():
    parser = argparse.ArgumentParser(description="Validação do dataset consolidado")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", action="store_true",
                        help="valida contra a contagem do baseline (default: projeto)")
    parser.add_argument("--split-tolerance", type=float, default=DEFAULT_SPLIT_TOLERANCE,
                        help="split group: desvio máximo de val e teste, como fração do total")
    parser.add_argument("--cvc-metadata", default=None,
                        help="metadata.csv do CVC-ClinicDB, para conferir sequências no split group")
    args = parser.parse_args()

    mode = "baseline" if args.baseline else "projeto"
    cfg = MODES[mode]
    expected_boxes = cfg["boxes"]
    expected_total_boxes = sum(expected_boxes.values())
    noise_expected = cfg["noise"]

    root = Path(args.data_dir)
    report = Report()
    info_path = root / SPLIT_INFO
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    split_mode = info.get("split_mode", "random")
    print(f"=== MODO: {mode} | split: {split_mode} ===")

    # random: contagens exatas do artigo. group: oficial menos o que o buffer do ETIS descartou.
    dropped_images = info.get("discarded_images_by_source", {}) if split_mode == "group" else {}
    dropped_boxes = info.get("discarded_boxes_by_source", {}) if split_mode == "group" else {}
    expected_images_src = {k: v - dropped_images.get(k, 0) for k, v in EXPECTED_IMAGES_BY_SOURCE.items()}
    expected_total_images = sum(expected_images_src.values())
    expected_boxes = {k: v - dropped_boxes.get(k, 0) for k, v in expected_boxes.items()}
    expected_total_boxes = sum(expected_boxes.values())

    # ---- modo gravado no dataset
    marker = root / MODE_MARKER
    found_mode = marker.read_text().strip() if marker.exists() else None
    report.check(found_mode == mode, f"dataset gerado no modo '{mode}'",
                 f"marcador do dataset: {found_mode!r}")
    if info:
        report.check(info.get("mode") == mode, f"{SPLIT_INFO} no modo '{mode}'",
                     f"encontrado {info.get('mode')!r}")

    images = {s: list_images(root / "images" / s) for s in SPLITS}
    labels = {s: list_labels(root / "labels" / s) for s in SPLITS}

    # ---- imagens
    total_images = sum(len(v) for v in images.values())
    report.check(total_images == expected_total_images,
                 f"total de imagens = {expected_total_images}", f"encontrado {total_images}")

    if split_mode == "random":
        for split in SPLITS:
            expected = EXPECTED_SPLIT_COUNTS[split]
            report.check(len(images[split]) == expected,
                         f"{split}: {expected} imagens", f"encontrado {len(images[split])}")
    else:
        slack = args.split_tolerance * EXPECTED_TOTAL_IMAGES
        for split in ("val", "test"):
            target = EXPECTED_SPLIT_COUNTS[split]
            report.check(abs(len(images[split]) - target) <= slack,
                         f"{split}: {target} imagens ± {slack:.0f} (tolerância do split por grupo)",
                         f"encontrado {len(images[split])}")
        report.check(len(images["train"]) > 0, "train não vazio")

    images_by_source = Counter(source_of(stem) for s in SPLITS for stem in images[s])
    for source, expected in expected_images_src.items():
        report.check(images_by_source[source] == expected,
                     f"{source}: {expected} imagens", f"encontrado {images_by_source[source]}")
    unknown = sorted(set(images_by_source) - set(EXPECTED_IMAGES_BY_SOURCE))
    report.check(not unknown, "todas as imagens pertencem a uma fonte conhecida",
                 f"fontes desconhecidas: {unknown}")

    for split in SPLITS:
        without_label = sorted(set(images[split]) - set(labels[split]))
        without_image = sorted(set(labels[split]) - set(images[split]))
        report.check(not without_label and not without_image,
                     f"{split}: imagens e labels em correspondência 1:1",
                     f"{len(without_label)} imagem(ns) sem label ({without_label[:3]}), "
                     f"{len(without_image)} label(s) sem imagem ({without_image[:3]})")

    overlaps = []
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            overlaps += [(a, b, s) for s in sorted(set(images[a]) & set(images[b]))]
    report.check(not overlaps, "nenhuma imagem em mais de um split",
                 f"{len(overlaps)} repetida(s), ex.: {overlaps[:3]}")

    unreadable = [f"{s}/{stem}" for s in SPLITS
                  for stem, path in images[s].items() if cv2.imread(str(path)) is None]
    report.check(not unreadable, "todas as imagens legíveis",
                 f"{len(unreadable)} ilegível(is), ex.: {unreadable[:3]}")

    # ---- caixas
    boxes_by_source, boxes_by_split = Counter(), Counter()
    box_count = {}  # stem -> nº de caixas
    bad_format, nested = [], []
    for split in SPLITS:
        for stem, label_path in labels[split].items():
            boxes = parse_label(label_path)
            box_count[stem] = len(boxes)
            boxes_by_source[source_of(stem)] += len(boxes)
            boxes_by_split[split] += len(boxes)

            file_ok = True
            for i, box in enumerate(boxes):
                problem = box_problems(box)
                if problem:
                    bad_format.append(f"{split}/{stem} box {i}: {problem}")
                    file_ok = False

            # o filtro de contenção do consolidate só vale para o HyperKvasir (modo projeto)
            if file_ok and source_of(stem) == "hyperkvasir":
                nested += [f"{split}/{stem}: box {i} dentro da box {j}"
                           for i, j in contained_pairs(boxes)]

    total_boxes = sum(boxes_by_source.values())
    report.check(total_boxes == expected_total_boxes,
                 f"total de caixas = {expected_total_boxes}", f"encontrado {total_boxes}")
    for source, expected in expected_boxes.items():
        report.check(boxes_by_source[source] == expected,
                     f"{source}: {expected} caixas", f"encontrado {boxes_by_source[source]}")
    report.check(not bad_format, "todas as caixas em formato YOLO válido",
                 f"{len(bad_format)} problema(s), ex.: {bad_format[:3]}")

    if cfg["check_nested"]:
        report.check(not nested, "HyperKvasir: nenhuma caixa 100% dentro de outra",
                     f"{len(nested)} caso(s), ex.: {nested[:3]}")

    for source in cfg["one_box_sources"]:
        wrong = [f"{stem}: {n}" for stem, n in box_count.items()
                 if source_of(stem) == source and n != 1]
        report.check(not wrong, f"{source}: exatamente 1 caixa por imagem",
                     f"{len(wrong)} imagem(ns), ex.: {wrong[:3]}")

    # ---- imagens de ruído do HyperKvasir
    noise_rows = [(img_id, expected, box_count.get(f"hyperkvasir_{img_id}"))
                  for img_id, expected in noise_expected.items()]
    noise_wrong = [f"{img_id}: esperado {expected}, encontrado {'ausente' if found is None else found}"
                   for img_id, expected, found in noise_rows if found != expected]
    noise_expected_total = sum(noise_expected.values())
    report.check(not noise_wrong,
                 f"imagens de ruído do HyperKvasir com as caixas esperadas no modo {mode} "
                 f"({len(noise_rows)} imagens, {noise_expected_total} caixas)",
                 f"{len(noise_wrong)} divergência(s), ex.: {noise_wrong[:3]}")

    report.check((root / "data.yaml").exists(), "data.yaml presente")

    if split_mode == "group":
        cvc_meta = Path(args.cvc_metadata) if args.cvc_metadata else None
        check_group_split(report, root, info, images, cvc_meta)

    # ---- contagem observada (informativa)
    print("\nContagem observada")
    for source in EXPECTED_IMAGES_BY_SOURCE:
        print(f"  {source}: {images_by_source[source]} imagens, {boxes_by_source[source]} caixas")
    for split in SPLITS:
        print(f"  {split}: {len(images[split])} imagens, {boxes_by_split[split]} caixas")
    print(f"  total: {total_images} imagens, {total_boxes} caixas")

    print(f"\nImagens de ruído do HyperKvasir (caixas no modo {mode}: esperado / encontrado)")
    for img_id, expected, found in noise_rows:
        print(f"  {img_id}: {expected} / {'ausente' if found is None else found}")
    found_total = sum(f for _, _, f in noise_rows if f is not None)
    print(f"  total: {noise_expected_total} / {found_total}")

    print()
    if report.failures:
        print(f"{report.failures} verificação(ões) falharam.")
        sys.exit(1)
    print(f"Dataset válido (modo {mode}).")


if __name__ == "__main__":
    main()