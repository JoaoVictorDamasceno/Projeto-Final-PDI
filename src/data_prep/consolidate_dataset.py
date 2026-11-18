"""
Consolidação de HyperKvasir, CVC-ClinicDB e ETIS-Larib em um dataset único
no formato Ultralytics (images/ e labels/ por split, mais data.yaml)

Fontes de bbox:
    HyperKvasir   -> bounding-boxes.json
    CVC / ETIS    -> derivada da máscara via mask_to_bbox()

Split 80/10/10 (--split-mode):

    random (default)  por imagem, com --split-seed (default 42). Com a seed 42 gera
                      exatamente o split de sempre (1446/181/181).
    group             por grupo, para não deixar frames quase idênticos em splits
                      diferentes. Sorteio estratificado por fonte:
                        CVC-ClinicDB  grupo = sequence_id do metadata.csv
                        ETIS-Larib    grupo = bloco de --etis-block-size ids consecutivos
                                      (não há metadata de sequência; a numeração é proxy).
                                      Imagens de treino a até --etis-buffer ids de uma
                                      imagem de val/teste são DESCARTADAS (ficam fora de
                                      todos os splits e constam no manifesto).
                        HyperKvasir   grupo = componente conectado de pHash <= --phash-threshold
                      As contagens por split não são exatas e o total fica abaixo de 1808
                      pelo descarte do ETIS. Esse split serve para medir o efeito do
                      vazamento, não para comparar com o número do artigo.

Modos (a saída vai para <out>/<modo>):

    projeto (default)
        CVC / ETIS    -> uma bbox por contorno externo da máscara, com filtro de
                         área mínima (ruído de máscara tratado em mask_to_bbox())
        HyperKvasir   -> uma bbox 100% contida em outra bbox da mesma imagem é
                         descartada (só a menor); a imagem e as demais boxes são mantidas

    baseline (--baseline) — nossa interpretação do artigo, sem nenhum filtro
        CVC / ETIS    -> UMA bbox por imagem, com os extremos de toda a máscara
                         (interpretação adotada do artigo, Seção 3.1; o artigo é ambíguo)
        HyperKvasir   -> todas as bboxes do JSON (label "polyp"), sem filtro de contenção

Com --split-mode random, o split não depende do modo: as mesmas 1808 imagens entram
nos dois, na mesma ordem e com a mesma seed, então a divisão treino/val/teste é idêntica.
Com group, o sorteio usa só imagens e grupos (não as caixas), então também é igual nos dois
modos, para a mesma --split-seed.

Uso:
    python src/data_prep/consolidate_dataset.py \
        --hyperkvasir data/raw/HyperKvasir \
        --cvc-clinicdb data/raw/CVC-ClinicDB \
        --etis-larib data/raw/ETIS-LaribPolypDB \
        --out data/processed [--baseline] [--split-mode random|group] [--split-seed 42]

Saída: data/processed/<pasta>, em que <pasta> é
    <modo>                                  se random e seed 42 (compatível com o que já existe)
    <modo>_<random|group>_s<seed>           nos demais casos
Além de images/, labels/ e data.yaml, grava mode.txt, split_info.json e
split_manifest.csv (imagem, fonte, grupo, split, modo, split_mode, split_seed).
"""

import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from mask_to_bbox import mask_to_bbox

SEED = 42
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
CLASSES = ["polyp"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".bmp"}
MODE_MARKER = "mode.txt"  # gravado na saída; lido pelo validate_dataset.py
SPLIT_INFO = "split_info.json"      # parâmetros e contagens do split; lido pelo validate_dataset.py
SPLIT_MANIFEST = "split_manifest.csv"
DISCARDED = "descartado"            # "split" das imagens fora de todos os splits (buffer do ETIS)
SOURCE_ORDER = ("hyperkvasir", "cvcclinicdb", "etislarib")  # ordem fixa: o sorteio é reprodutível

DEFAULT_SPLIT_SEED = SEED
DEFAULT_ETIS_BLOCK = 12      # ids consecutivos por bloco (calibrado nos pares de amostras.csv)
DEFAULT_ETIS_BUFFER = 4      # os 9 pares confirmados do mesmo vídeo estão a <= 4 ids
DEFAULT_PHASH_THRESHOLD = 4  # mesma definição de pHash e limiar da auditoria (analise.py)

PixelBox = tuple[float, float, float, float]  # xmin, ymin, xmax, ymax


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    cx: float
    cy: float
    bw: float
    bh: float

    def as_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.bw:.6f} {self.bh:.6f}"

    def is_valid(self) -> bool:
        in_range = all(0.0 <= v <= 1.0 for v in (self.cx, self.cy, self.bw, self.bh))
        has_area = self.bw > 0 and self.bh > 0
        return in_range and has_area


@dataclass(frozen=True)
class Sample:
    image_path: Path
    boxes: list[YoloBox]
    source: str


@dataclass
class Audit:
    # contagens acumuladas durante a coleta, usadas no resumo final
    images_analyzed: dict[str, int] = field(default_factory=dict)   # fonte -> nº de imagens
    contained_removed: dict[str, int] = field(default_factory=dict)  # id HyperKvasir -> nº de boxes removidas


def pixel_area(x1, y1, x2, y2) -> float:
    return (x2 - x1) * (y2 - y1)


def pixel_bbox_to_yolo(x1, y1, x2, y2, img_w, img_h, class_id: int = 0) -> YoloBox:
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return YoloBox(class_id, cx, cy, bw, bh)


def is_inside(inner: PixelBox, outer: PixelBox) -> bool:
    # 100% dentro: os quatro lados de `inner` estão dentro (ou encostados) nos de `outer`
    return (inner[0] >= outer[0] and inner[1] >= outer[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def drop_contained_boxes(boxes: list[PixelBox]) -> tuple[list[PixelBox], list[PixelBox]]:
    # Retorna (mantidas, descartadas). Uma box é descartada se estiver 100% dentro de
    # outra box maior; só a menor sai. Se duas boxes forem idênticas, sobra a primeira.
    kept, dropped = [], []
    for i, inner in enumerate(boxes):
        inner_area = pixel_area(*inner)
        contained = False
        for j, outer in enumerate(boxes):
            if i == j or not is_inside(inner, outer):
                continue
            outer_area = pixel_area(*outer)
            if outer_area > inner_area or (outer_area == inner_area and j < i):
                contained = True
                break
        (dropped if contained else kept).append(inner)
    return kept, dropped


def load_hyperkvasir_annotations(json_path: Path) -> dict:
    with open(json_path, "r") as f:
        return json.load(f)


def hyperkvasir_boxes_for_image(annotations: dict, img_id: str, img_w: int, img_h: int,
                                audit: Audit, drop_contained: bool = True) -> list[YoloBox]:
    entry = annotations.get(img_id)
    if not entry or not entry.get("bbox"):
        return []

    pixel_boxes = [
        (box["xmin"], box["ymin"], box["xmax"], box["ymax"])
        for box in entry["bbox"]
        if box.get("label") == "polyp"
    ]

    # baseline: as caixas do JSON ficam como vieram
    if drop_contained:
        kept, dropped = drop_contained_boxes(pixel_boxes)
    else:
        kept, dropped = pixel_boxes, []

    for box in dropped:
        print(f"[filtro] bbox contida em outra descartada em hyperkvasir/{img_id}: área={pixel_area(*box):.0f}px²")
    if dropped:
        audit.contained_removed[img_id] = len(dropped)

    boxes = []
    for x1, y1, x2, y2 in kept:
        yolo_box = pixel_bbox_to_yolo(x1, y1, x2, y2, img_w, img_h)
        if yolo_box.is_valid():
            boxes.append(yolo_box)
        else:
            print(f"[aviso] bbox inválida descartada em hyperkvasir/{img_id}: ({x1}, {y1}, {x2}, {y2})")
    return boxes


def collect_hyperkvasir(root: Path, audit: Audit, drop_contained: bool = True) -> list[Sample]:
    img_dir = root / "images"
    json_path = root / "bounding-boxes.json"

    if not img_dir.exists() or not json_path.exists():
        print(f"[aviso] HyperKvasir: 'images' ou 'bounding-boxes.json' não encontrados em {root}, pulando")
        return []

    annotations = load_hyperkvasir_annotations(json_path)
    samples = []
    analyzed = 0

    for img_path in sorted(img_dir.glob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[aviso] HyperKvasir: não consegui abrir {img_path}, pulando")
            continue
        analyzed += 1
        h, w = img.shape[:2]

        boxes = hyperkvasir_boxes_for_image(annotations, img_path.stem, w, h, audit, drop_contained)
        if boxes:
            samples.append(Sample(img_path, boxes, "hyperkvasir"))

    audit.images_analyzed["hyperkvasir"] = analyzed
    return samples


def find_matching_mask(img_path: Path, mask_dir: Path) -> Path | None:
    same_name = mask_dir / img_path.name
    if same_name.exists():
        return same_name

    # a extensão da máscara pode diferir da imagem (ex.: .png vs .tif)
    candidates = list(mask_dir.glob(f"{img_path.stem}.*"))
    return candidates[0] if candidates else None


def mask_boxes_for_image(mask_path: Path, whole_mask: bool = False) -> list[YoloBox]:
    boxes = []
    for pixel_box in mask_to_bbox(mask_path, whole_mask=whole_mask):
        yolo_box = pixel_bbox_to_yolo(
            pixel_box.x1, pixel_box.y1, pixel_box.x2, pixel_box.y2,
            pixel_box.img_w, pixel_box.img_h,
        )
        if yolo_box.is_valid():
            boxes.append(yolo_box)
        else:
            print(f"[aviso] bbox inválida descartada em {mask_path.name}: "
                  f"({pixel_box.x1}, {pixel_box.y1}, {pixel_box.x2}, {pixel_box.y2})")
    return boxes


def collect_mask_based(root: Path, source_name: str, img_folder: str, mask_folder: str,
                       audit: Audit, whole_mask: bool = False) -> list[Sample]:
    img_dir = root / img_folder
    mask_dir = root / mask_folder

    if not img_dir.exists():
        print(f"[aviso] {source_name}: pasta de imagens não encontrada em {img_dir}, pulando")
        return []

    samples = []
    analyzed = 0
    for img_path in sorted(img_dir.glob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        mask_path = find_matching_mask(img_path, mask_dir)
        if mask_path is None:
            print(f"[aviso] {source_name}: máscara não encontrada para {img_path.name}, pulando")
            continue
        analyzed += 1

        boxes = mask_boxes_for_image(mask_path, whole_mask)
        if boxes:
            samples.append(Sample(img_path, boxes, source_name))

    audit.images_analyzed[source_name] = analyzed
    return samples


def collect_all_samples(hyperkvasir_dir: Path, cvc_dir: Path, etis_dir: Path,
                        audit: Audit, baseline: bool = False) -> dict[str, list[Sample]]:
    return {
        "hyperkvasir": collect_hyperkvasir(hyperkvasir_dir, audit, drop_contained=not baseline),
        "cvcclinicdb": collect_mask_based(cvc_dir, "cvcclinicdb", "PNG/Original", "PNG/Ground Truth",
                                          audit, whole_mask=baseline),
        "etislarib": collect_mask_based(etis_dir, "etislarib", "images", "masks",
                                        audit, whole_mask=baseline),
    }


def split_dataset(samples: list[Sample], ratios: dict, seed: int) -> dict[str, list[Sample]]:
    shuffled = samples.copy()
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    # round() em vez de int(): com 1808 imagens dá 1446/181/181 (como no artigo);
    # int() daria 1446/180/182. O teste fica com o restante.
    n_train = round(n * ratios["train"])
    n_val = round(n * ratios["val"])

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def phash_of(path: Path) -> int:
    # mesma definição da auditoria (analise.py): cinza, 32x32, DCT, bloco 8x8, mediana sem o DC
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Imagem ilegível: {path}")
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8]
    med = np.median(low[1:, 1:])
    value = 0
    for bit in (low > med).flatten():
        value = (value << 1) | int(bit)
    return value


def frame_number(sample: Sample) -> int:
    return int(sample.image_path.stem)


def read_cvc_sequences(metadata_path: Path) -> dict[int, str]:
    with open(metadata_path, newline="", encoding="utf-8-sig") as f:
        return {int(r["frame_id"]): r["sequence_id"] for r in csv.DictReader(f)}


def group_cvc(samples: list[Sample], metadata_path: Path) -> dict[str, str]:
    # image_path -> grupo (sequence_id). Frame fora do metadata vira grupo próprio, com aviso.
    seq = read_cvc_sequences(metadata_path)
    groups = {}
    for s in samples:
        frame = frame_number(s)
        if frame not in seq:
            print(f"[aviso] cvcclinicdb_{frame} sem sequência no metadata.csv: grupo próprio")
        groups[str(s.image_path)] = f"cvc_seq_{seq[frame]}" if frame in seq else f"cvc_frame_{frame}"
    return groups


def group_etis(samples: list[Sample], block_size: int) -> dict[str, str]:
    # Sem metadata de sequência: bloco de ids consecutivos. Ligar vizinhos por "diferença <= K"
    # encadearia tudo num grupo só, porque a numeração é quase contígua.
    return {str(s.image_path): f"etis_bloco_{frame_number(s) // block_size}" for s in samples}


def group_hyperkvasir(samples: list[Sample], threshold: int) -> dict[str, str]:
    # componentes conectados de pHash com distância de Hamming <= threshold
    ordered = sorted(samples, key=lambda s: s.image_path.name)
    hashes = [phash_of(s.image_path) for s in ordered]
    parent = list(range(len(ordered)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            if (hashes[i] ^ hashes[j]).bit_count() <= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)  # raiz = menor índice, determinístico
    return {str(s.image_path): f"hk_{ordered[find(i)].image_path.stem}" for i, s in enumerate(ordered)}


def assign_groups(group_sizes: dict[str, int], ratios: dict, rng: random.Random) -> dict[str, str]:
    # Sorteia grupos para test, depois val; o resto vai para train. Um grupo só entra se deixar
    # a contagem mais perto da meta, então o desvio fica pequeno mesmo com grupos grandes.
    total = sum(group_sizes.values())
    order = sorted(group_sizes)
    rng.shuffle(order)
    assignment = {}
    for split in ("test", "val"):
        target = round(total * ratios[split])
        count = 0
        for g in order:
            if count >= target:
                break
            if g in assignment:
                continue
            if abs(count + group_sizes[g] - target) < abs(count - target):
                assignment[g] = split
                count += group_sizes[g]
    return {g: assignment.get(g, "train") for g in group_sizes}


def build_groups(samples_by_source: dict[str, list[Sample]], cvc_metadata: Path, etis_block: int,
                 phash_threshold: int, required: bool) -> dict[str, str]:
    # image_path -> grupo. Com required=False (split random), a falta do metadata do CVC não
    # interrompe: o grupo fica "n/d" e o manifesto só perde essa informação.
    groups: dict[str, str] = {}
    for source in SOURCE_ORDER:
        samples = samples_by_source.get(source, [])
        if not samples:
            continue
        if source == "cvcclinicdb":
            if cvc_metadata.exists():
                groups.update(group_cvc(samples, cvc_metadata))
            elif required:
                raise SystemExit(f"metadata.csv do CVC-ClinicDB não encontrado em {cvc_metadata} "
                                 "(use --cvc-metadata)")
            else:
                print(f"[aviso] {cvc_metadata} não existe: grupos do CVC ficam 'n/d' no manifesto")
                groups.update({str(s.image_path): "n/d" for s in samples})
        elif source == "etislarib":
            groups.update(group_etis(samples, etis_block))
        else:
            groups.update(group_hyperkvasir(samples, phash_threshold))
    return groups


def split_dataset_by_group(samples_by_source: dict[str, list[Sample]], groups: dict[str, str],
                           ratios: dict, seed: int, etis_buffer: int
                           ) -> tuple[dict[str, list[Sample]], list[Sample]]:
    # Retorna (splits, descartadas). Sorteio de grupos estratificado por fonte.
    rng = random.Random(seed)
    splits: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    discarded: list[Sample] = []

    for source in SOURCE_ORDER:
        samples = samples_by_source.get(source, [])
        if not samples:
            continue
        src_groups = {str(s.image_path): groups[str(s.image_path)] for s in samples}

        sizes = defaultdict(int)
        for s in samples:
            sizes[src_groups[str(s.image_path)]] += 1
        assignment = assign_groups(dict(sizes), ratios, rng)

        by_split = defaultdict(list)
        for s in sorted(samples, key=lambda s: s.image_path.name):
            by_split[assignment[src_groups[str(s.image_path)]]].append(s)

        if source == "etislarib":
            # buffer: treino a <= etis_buffer ids de uma imagem de val/teste fica de fora
            held_out = [frame_number(s) for s in by_split["val"] + by_split["test"]]
            kept = []
            for s in by_split["train"]:
                if any(abs(frame_number(s) - h) <= etis_buffer for h in held_out):
                    discarded.append(s)
                else:
                    kept.append(s)
            by_split["train"] = kept

        for name in splits:
            splits[name].extend(by_split[name])
    return splits, discarded


def output_folder_name(mode: str, split_mode: str, split_seed: int) -> str:
    # random + seed 42 mantém o nome antigo; os demais ganham sufixo e nunca sobrescrevem
    if split_mode == "random" and split_seed == DEFAULT_SPLIT_SEED:
        return mode
    return f"{mode}_{split_mode}_s{split_seed}"


def write_split_manifest(out_root: Path, rows: list[dict]) -> None:
    fields = ["imagem", "fonte", "grupo", "split", "modo", "split_mode", "split_seed"]
    with open(out_root / SPLIT_MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def clean_output(out_root: Path) -> None:
    # Apaga images/ e labels/ de execuções anteriores. Sem isso, uma imagem que
    # muda de split entre execuções fica nos dois (o arquivo antigo não é removido).
    for sub in ("images", "labels"):
        shutil.rmtree(out_root / sub, ignore_errors=True)


def write_split(samples: list[Sample], split_name: str, out_root: Path) -> None:
    img_out = out_root / "images" / split_name
    lbl_out = out_root / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for sample in samples:
        new_stem = f"{sample.source}_{sample.image_path.stem}"  # evita colisão entre datasets
        shutil.copy2(sample.image_path, img_out / f"{new_stem}{sample.image_path.suffix.lower()}")

        lines = [box.as_line() for box in sample.boxes]
        (lbl_out / f"{new_stem}.txt").write_text("\n".join(lines))


def write_data_yaml(out_root: Path) -> Path:
    data_yaml = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASSES),
        "names": CLASSES,
    }
    yaml_path = out_root / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)
    return yaml_path


def print_final_summary(samples_by_source: dict[str, list[Sample]], audit: Audit, mode: str) -> None:
    print("\n" + "=" * 60)
    print(f"RESUMO FINAL (modo: {mode})")
    print("=" * 60)

    total_analyzed = sum(audit.images_analyzed.values())
    total_samples = sum(len(s) for s in samples_by_source.values())
    total_boxes = sum(len(sample.boxes) for s in samples_by_source.values() for sample in s)
    print(f"Imagens analisadas: {total_analyzed}")
    print(f"Imagens com ao menos 1 bbox (no dataset): {total_samples}")
    print(f"Total de bboxes: {total_boxes}")
    for source, samples in samples_by_source.items():
        n_boxes = sum(len(sample.boxes) for sample in samples)
        print(f"  {source}: {audit.images_analyzed.get(source, 0)} analisadas, "
              f"{len(samples)} no dataset, {n_boxes} bboxes")

    n_removed = sum(audit.contained_removed.values())
    print(f"\nHyperKvasir: {n_removed} bbox(es) removida(s) por estarem contidas em outra, "
          f"em {len(audit.contained_removed)} imagem(ns)")


def parse_args():
    parser = argparse.ArgumentParser(description="Consolidação do dataset de pólipos")
    parser.add_argument("--hyperkvasir", required=True)
    parser.add_argument("--cvc-clinicdb", required=True)
    parser.add_argument("--etis-larib", required=True)
    parser.add_argument("--out", required=True,
                        help="pasta base; a saída vai para <out>/<modo>")
    parser.add_argument("--baseline", action="store_true",
                        help="nossa interpretação do artigo: caixa única pela máscara inteira "
                             "(CVC/ETIS) e HyperKvasir sem filtro de contenção")
    parser.add_argument("--split-mode", choices=("random", "group"), default="random",
                        help="random: por imagem (padrão); group: por grupo, sem frames "
                             "quase idênticos em splits diferentes")
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED,
                        help="semente do split (independente da semente de treino); "
                             "random + 42 reproduz o split de sempre")
    parser.add_argument("--cvc-metadata", default=None,
                        help="metadata.csv do CVC-ClinicDB (padrão: <cvc-clinicdb>/metadata.csv)")
    parser.add_argument("--etis-block-size", type=int, default=DEFAULT_ETIS_BLOCK,
                        help="ids consecutivos por bloco do ETIS (grupo)")
    parser.add_argument("--etis-buffer", type=int, default=DEFAULT_ETIS_BUFFER,
                        help="group: treino do ETIS a até N ids de val/teste é descartado")
    parser.add_argument("--phash-threshold", type=int, default=DEFAULT_PHASH_THRESHOLD,
                        help="HyperKvasir: distância de Hamming máxima para o mesmo grupo")
    return parser.parse_args()


def build_split_info(args, mode, folder, splits, discarded, groups, samples_by_source) -> dict:
    def source_of_sample(sample):
        return sample.source

    counts = {name: defaultdict(int) for name in splits}
    for name, items in splits.items():
        for sample in items:
            counts[name][source_of_sample(sample)] += 1

    # grupos que aparecem em mais de um split (descartadas não contam) e imagens de val/teste
    # cujo grupo também está no treino: mede a exposição do split sob a definição de grupo
    group_splits = defaultdict(set)
    for name, items in splits.items():
        for sample in items:
            group_splits[groups[str(sample.image_path)]].add(name)
    exposed = defaultdict(int)
    for name in ("val", "test"):
        for sample in splits[name]:
            g = groups[str(sample.image_path)]
            if g != "n/d" and "train" in group_splits[g]:
                exposed[f"{name}_{sample.source}"] += 1

    return {
        "mode": mode,
        "folder": folder,
        "split_mode": args.split_mode,
        "split_seed": args.split_seed,
        "params": {"etis_block_size": args.etis_block_size, "etis_buffer": args.etis_buffer,
                   "phash_threshold": args.phash_threshold},
        "group_definition": {"cvcclinicdb": "sequence_id do metadata.csv",
                             "etislarib": f"bloco de {args.etis_block_size} ids (proxy numérico)",
                             "hyperkvasir": f"pHash <= {args.phash_threshold}, componentes conectados"},
        "split_counts": {name: dict(c) for name, c in counts.items()},
        "discarded_images": len(discarded),
        "discarded_images_by_source": dict(_count_by_source(discarded)),
        "discarded_boxes_by_source": dict(_boxes_by_source(discarded)),
        "groups_in_more_than_one_split": sum(1 for v in group_splits.values() if len(v) > 1),
        "val_test_images_with_group_in_train": dict(exposed),
    }


def _count_by_source(samples: list[Sample]) -> dict[str, int]:
    out = defaultdict(int)
    for s in samples:
        out[s.source] += 1
    return out


def _boxes_by_source(samples: list[Sample]) -> dict[str, int]:
    out = defaultdict(int)
    for s in samples:
        out[s.source] += len(s.boxes)
    return out


def main():
    args = parse_args()
    mode = "baseline" if args.baseline else "projeto"
    folder = output_folder_name(mode, args.split_mode, args.split_seed)
    print(f"=== MODO: {mode} | split: {args.split_mode} (seed {args.split_seed}) | pasta: {folder} ===")

    audit = Audit()
    samples_by_source = collect_all_samples(
        Path(args.hyperkvasir), Path(args.cvc_clinicdb), Path(args.etis_larib),
        audit, baseline=args.baseline,
    )
    for source, samples in samples_by_source.items():
        print(f"{source}: {len(samples)} imagens coletadas")

    all_samples = [s for source_samples in samples_by_source.values() for s in source_samples]
    if not all_samples:
        raise SystemExit("Nenhuma amostra encontrada, confere os caminhos passados")

    cvc_metadata = Path(args.cvc_metadata) if args.cvc_metadata else Path(args.cvc_clinicdb) / "metadata.csv"
    groups = build_groups(samples_by_source, cvc_metadata, args.etis_block_size,
                          args.phash_threshold, required=args.split_mode == "group")

    discarded: list[Sample] = []
    if args.split_mode == "random":
        splits = split_dataset(all_samples, SPLIT_RATIOS, args.split_seed)
    else:
        splits, discarded = split_dataset_by_group(samples_by_source, groups, SPLIT_RATIOS,
                                                   args.split_seed, args.etis_buffer)

    out_root = Path(args.out) / folder
    out_root.mkdir(parents=True, exist_ok=True)
    clean_output(out_root)
    (out_root / MODE_MARKER).write_text(mode)
    for split_name, split_samples in splits.items():
        write_split(split_samples, split_name, out_root)
        print(f"{split_name}: {len(split_samples)} imagens")
    if discarded:
        print(f"descartadas (buffer do ETIS): {len(discarded)} imagens")

    manifest_rows = []
    for split_name, items in list(splits.items()) + [(DISCARDED, discarded)]:
        for sample in items:
            manifest_rows.append({
                "imagem": f"{sample.source}_{sample.image_path.stem}{sample.image_path.suffix.lower()}",
                "fonte": sample.source, "grupo": groups[str(sample.image_path)], "split": split_name,
                "modo": mode, "split_mode": args.split_mode, "split_seed": args.split_seed})
    write_split_manifest(out_root, manifest_rows)
    info = build_split_info(args, mode, folder, splits, discarded, groups, samples_by_source)
    (out_root / SPLIT_INFO).write_text(json.dumps(info, indent=2, ensure_ascii=False))

    yaml_path = write_data_yaml(out_root)

    print_final_summary(samples_by_source, audit, mode)
    print("\nSplit por fonte (train / val / test):")
    for source in SOURCE_ORDER:
        c = [info["split_counts"][n].get(source, 0) for n in ("train", "val", "test")]
        print(f"  {source}: {c[0]} / {c[1]} / {c[2]}")
    print(f"Grupos em mais de um split: {info['groups_in_more_than_one_split']}")
    print(f"Imagens de val/teste com grupo no treino: {info['val_test_images_with_group_in_train']}")

    print(f"\nDataset unificado ({mode}, split {args.split_mode}) e pronto em: {out_root}")
    print(f"Arquivo de configuração para o YOLO: {yaml_path}")


if __name__ == "__main__":
    main()