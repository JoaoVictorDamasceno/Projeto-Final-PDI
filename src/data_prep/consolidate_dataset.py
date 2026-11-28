"""
Consolida HyperKvasir, CVC-ClinicDB e ETIS-Larib em um dataset no formato Ultralytics.
A saída vai para <out>/<boxes>_<split>, a menos que --output-name escolha outro nome.
O manifest.json descreve as escolhas.

    python src/data_prep/consolidate_dataset.py \
        --hyperkvasir data/raw/HyperKvasir \
        --cvc-clinicdb data/raw/CVC-ClinicDB \
        --etis-larib data/raw/ETIS-LaribPolypDB \
        --out data/processed --boxes whole-mask --split random
"""

import argparse
from pathlib import Path

from core.boxes import STRATEGIES
from core.sources import INTERNAL, print_collection
from core.split import RATIOS, SEED, grouped_split, load_group_of, print_splits, random_split
from core.writer import build_manifest, write_dataset

HERE = Path(__file__).resolve().parent

BOXES_HELP = (
    "como nasce a caixa. whole-mask: CVC/ETIS recebem uma caixa por imagem, com os extremos de toda "
    "a máscara, e o HyperKvasir mantém todas as caixas do JSON (como no artigo). components: uma caixa "
    "por região da máscara, ignorando regiões menores que 2 px, e no HyperKvasir some a caixa contida "
    "em outra."
)
SPLIT_HELP = (
    "como separar treino/val/teste. random: sorteia imagens, então frames vizinhos de um mesmo vídeo "
    "podem cair em splits diferentes. grouped: sorteia sequências inteiras de frames, fonte por fonte, "
    "sem vazamento entre treino e teste (grupos em groups.json)."
)


def parse_args():
    parser = argparse.ArgumentParser(description="Consolidação do dataset de pólipos")
    parser.add_argument("--hyperkvasir", required=True)
    parser.add_argument("--cvc-clinicdb", required=True)
    parser.add_argument("--etis-larib", required=True)
    parser.add_argument("--out", required=True, help="pasta base de saída")
    parser.add_argument("--output-name",
                        help="nome da subpasta de saída (padrão: <boxes>_<split>); usado pelo pipeline legado")
    parser.add_argument("--boxes", required=True, choices=STRATEGIES, help=BOXES_HELP)
    parser.add_argument("--split", required=True, choices=("random", "grouped"), help=SPLIT_HELP)
    parser.add_argument("--groups-file", default=str(HERE / "groups.json"))
    return parser.parse_args()


def main():
    args = parse_args()
    output_name = args.output_name or f"{args.boxes}_{args.split}"
    if Path(output_name).name != output_name:
        raise SystemExit("--output-name deve ser apenas um nome de pasta, sem caminho")
    out_root = Path(args.out) / output_name
    print(f"=== boxes: {args.boxes} | split: {args.split} | saída: {out_root} ===")

    roots = {
        "hyperkvasir": Path(args.hyperkvasir),
        "cvcclinicdb": Path(args.cvc_clinicdb),
        "etislarib": Path(args.etis_larib),
    }
    collected = {name: collect(roots[name], args.boxes) for name, collect in INTERNAL.items()}
    print_collection(collected)

    samples = [s for result in collected.values() for s in result.samples]
    if not samples:
        raise SystemExit("Nenhuma amostra encontrada, confere os caminhos passados")

    group_of = None
    if args.split == "random":
        splits = random_split(samples)
    else:
        group_of = load_group_of(Path(args.groups_file))
        splits = grouped_split(samples, group_of)

    manifest = build_manifest(boxes=args.boxes, split=args.split, seed=SEED, ratios=RATIOS,
                              splits=splits, collected=collected, group_of=group_of)
    yaml_path = write_dataset(out_root, splits, manifest)

    print()
    print_splits(splits)
    print(f"\nDataset pronto em: {out_root}\nConfiguração do YOLO: {yaml_path}")


if __name__ == "__main__":
    main()
