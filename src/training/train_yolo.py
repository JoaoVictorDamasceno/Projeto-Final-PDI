"""
Fine-tuning das variantes nano/medium/xl do YOLOv8, YOLOv9 e YOLOv11 a partir
de pesos pré-treinados em COCO, com os hiperparâmetros usados no artigo:
imgsz 640, 100 épocas, batch 16, Adam (lr 1e-3), cosine scheduler.

Obs: o YOLOv9 não segue a nomenclatura n/m/xl oficialmente. Pra manter a
comparação equivalente, usamos YOLOv9t (~nano), YOLOv9m (~medium) e
YOLOv9e (~extra large), conforme a nota de rodapé do artigo.

O manifesto é gravado a cada modelo concluído e um erro em um modelo não
interrompe os demais; o script sai com código 1 se algum treino falhar.
Com --seed diferente de 42, os resultados vão para pastas e manifesto próprios
(training_manifest_s<seed>.json), sem tocar nos treinos existentes.

python src/training/train_yolo.py --data data/processed/<modo>/data.yaml \
    --project results/checkpoints/<modo> --variants n m

requer: pip install ultralytics
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

MODEL_MAP = {
    ("yolov8", "n"): "yolov8n.pt",
    ("yolov8", "m"): "yolov8m.pt",
    ("yolov8", "xl"): "yolov8x.pt",
    ("yolov9", "n"): "yolov9t.pt",
    ("yolov9", "m"): "yolov9m.pt",
    ("yolov9", "xl"): "yolov9e.pt",
    ("yolov11", "n"): "yolo11n.pt",
    ("yolov11", "m"): "yolo11m.pt",
    ("yolov11", "xl"): "yolo11x.pt",
}

TRAIN_HPARAMS = dict(
    imgsz=640,
    epochs=100,
    batch=16,
    optimizer="Adam",
    lr0=1e-3,
    cos_lr=True,
    seed=42,
    patience=0,  # sem early stopping, pra bater as 100 épocas do artigo mesmo
    workers=2,
)
DEFAULT_SEED = TRAIN_HPARAMS["seed"]


def train_one(arch, variant, data_yaml, project_dir, device, seed, imgsz):
    weights = MODEL_MAP[(arch, variant)]
    suffix = "" if seed == DEFAULT_SEED else f"_s{seed}"
    run_name = f"{arch}_{variant}_base{suffix}"
    print(f"\n=== treinando {arch} ({variant}) a partir de {weights} (seed {seed}) ===")

    model = YOLO(weights)
    model.train(data=data_yaml, project=project_dir, name=run_name, device=device,
                **{**TRAIN_HPARAMS, "seed": seed, "imgsz": imgsz})

    # o Ultralytics cria "<nome>2" se a pasta já existe; o trainer sabe o caminho real
    return str(Path(model.trainer.best))


def main():
    parser = argparse.ArgumentParser(description="Treino das variantes YOLO")
    parser.add_argument("--data", required=True, help="caminho pro data.yaml")
    parser.add_argument("--project", default="results/checkpoints")
    parser.add_argument("--device", default="0", help="id da GPU ou 'cpu'")
    parser.add_argument("--models", nargs="+", default=["yolov8", "yolov9", "yolov11"])
    parser.add_argument("--variants", nargs="+", default=["n", "m"],
                        help="xl não é treinado por padrão (não cabe em 12 GB com batch 16); "
                             "ex: --variants m")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="semente do treino; valores != 42 usam pasta e manifesto próprios")
    parser.add_argument("--imgsz", type=int, default=TRAIN_HPARAMS["imgsz"])
    args = parser.parse_args()

    manifest_name = ("training_manifest.json" if args.seed == DEFAULT_SEED
                     else f"training_manifest_s{args.seed}.json")
    manifest_path = Path(args.project) / manifest_name
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    gpu = (torch.cuda.get_device_name(int(args.device))
           if torch.cuda.is_available() and str(args.device).isdigit() else str(args.device))
    print(f"[versões] ultralytics={ultralytics.__version__} torch={torch.__version__} gpu={gpu}")
    env_path = manifest_path.with_name(manifest_path.name.replace("manifest", "env"))
    with open(env_path, "w") as f:
        json.dump({"ultralytics": ultralytics.__version__, "torch": torch.__version__, "gpu": gpu,
                   "hparams": {**TRAIN_HPARAMS, "seed": args.seed, "imgsz": args.imgsz}}, f, indent=2)

    # Mescla com o manifesto existente: treinar só algumas variantes não apaga as outras.
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    failed = []

    for arch in args.models:
        for variant in args.variants:
            if (arch, variant) not in MODEL_MAP:
                print(f"[aviso] combinação não mapeada: {arch}/{variant}, pulando")
                continue
            key = f"{arch}_{variant}"
            try:
                manifest[key] = train_one(arch, variant, args.data, args.project,
                                          args.device, args.seed, args.imgsz)
            except Exception as e:
                print(f"[erro] falha ao treinar {key}: {e}")
                failed.append(key)
            else:
                with open(manifest_path, "w") as f:
                    json.dump(manifest, f, indent=2)
            finally:
                gc.collect()
                torch.cuda.empty_cache()

    print(f"\nmanifesto salvo em: {manifest_path}")
    for k, v in manifest.items():
        print(f"  {k}: {v}")

    if failed:
        print(f"\n[erro] treinos que falharam: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()