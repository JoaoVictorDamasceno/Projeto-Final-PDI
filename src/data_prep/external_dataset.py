"""
Prepara um dataset externo só para teste (sem split): tudo vai para a pasta test.
A saída vai para <out>/<source>_<boxes>.

    python src/data_prep/external_dataset.py \
    --source bkai \
    --root data/raw/bkai-igh-neopolyp \
    --out data/external \
    --boxes whole-mask \
    --limit 181
"""

import argparse
from pathlib import Path

from core.boxes import STRATEGIES
from core.sources import EXTERNAL, print_collection
from core.split import SEED, print_splits, subsample
from core.writer import build_manifest, write_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Dataset externo só de teste")
    parser.add_argument("--source", required=True, choices=EXTERNAL)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--boxes", required=True, choices=STRATEGIES,
                        help="whole-mask: uma caixa por imagem; components: uma caixa por região da máscara")
    parser.add_argument("--limit", type=int, help="usa só N imagens, sorteadas com --seed (padrão: todas)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--keep-empty", action="store_true",
                        help="mantém imagens sem pólipo, com label vazio (padrão: descarta, como nos datasets internos)")
    return parser.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.out) / f"{args.source}_{args.boxes}"
    print(f"=== {args.source} | boxes: {args.boxes} | limit: {args.limit} | keep-empty: {args.keep_empty} ===")

    collected = {args.source: EXTERNAL[args.source](Path(args.root), args.boxes, args.keep_empty)}
    print_collection(collected)

    samples = collected[args.source].samples
    if args.limit:
        samples = subsample(samples, args.limit, args.seed)
    if not samples:
        raise SystemExit("Nenhuma amostra encontrada, confere os caminhos passados")

    splits = {"test": samples}
    manifest = build_manifest(boxes=args.boxes, split="test-only", seed=args.seed, splits=splits,
                              collected=collected, extra={"limit": args.limit, "keep_empty": args.keep_empty})
    yaml_path = write_dataset(out_root, splits, manifest, test_only=True)

    print()
    print_splits(splits)
    print(f"\nDataset pronto em: {out_root}\nConfiguração do YOLO: {yaml_path}")


if __name__ == "__main__":
    main()
