"""
Exporta os modelos treinados (FP32) pra engine TensorRT em FP16.
O .pt original fica intacto, guardado separado pra comparação depois.

O engine só vale para a GPU e a versão do TensorRT em que foi gerado: exporte
na máquina que fará o benchmark. Versões e nome da GPU ficam no manifesto
(o benchmark ignora esses campos extras). Se alguma exportação falhar, o
manifesto é gravado com as que funcionaram e o script sai com código 1.

python quantize_tensorrt.py --manifest results/checkpoints/training_manifest.json

requer: pip install ultralytics tensorrt (tensorrt precisa bater com o
driver CUDA da GPU de inferência)
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO


def environment(device: str) -> dict:
    try:
        import tensorrt
        trt_version = tensorrt.__version__
    except Exception:
        trt_version = None
    gpu = (torch.cuda.get_device_name(int(device))
           if torch.cuda.is_available() and str(device).isdigit() else str(device))
    return {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "tensorrt": trt_version, "gpu": gpu}


def quantize_model(weights_path: str, imgsz: int, device: str, workspace: int, half: bool = True) -> str:
    model = YOLO(weights_path)
    exported = model.export(
        format="engine",
        imgsz=imgsz,
        half=half,
        device=device,
        workspace=workspace,
        simplify=True,
    )
    engine = Path(str(exported))
    if not engine.is_file():
        raise FileNotFoundError(f"engine não encontrado após a exportação: {engine}")
    return str(engine)


def main():
    parser = argparse.ArgumentParser(description="Quantização FP16 via TensorRT")
    parser.add_argument("--manifest", required=True, help="json do train_yolo.py (modelo -> .pt)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="id da GPU de inferência")
    parser.add_argument("--workspace", type=int, default=4,
                        help="GB de workspace do TensorRT (valor do projeto: 4); reduzir para GPUs "
                             "pequenas pode limitar as táticas disponíveis e mudar o FPS do engine")
    parser.add_argument("--out-manifest", default="results/checkpoints/quant_manifest.json")
    args = parser.parse_args()

    with open(args.manifest) as f:
        training_manifest = json.load(f)

    env = environment(args.device)
    print(f"[versões] {env}")

    quant_manifest = {}
    failed = []
    for model_key, weights_path in training_manifest.items():
        print(f"\n=== quantizando (FP16) {model_key} ===")
        try:
            engine_path = quantize_model(weights_path, args.imgsz, args.device,
                                         args.workspace, half=True)
        except Exception as e:
            print(f"[erro] falha ao quantizar {model_key}: {e}")
            failed.append(model_key)
            continue

        quant_manifest[model_key] = {
            "base_fp32_pt": weights_path,
            "fp16_engine": engine_path,
            "imgsz": args.imgsz,
            "workspace": args.workspace,
            "ambiente": env,
        }

    out_path = Path(args.out_manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(quant_manifest, f, indent=2)

    print(f"\nmanifesto de quantização salvo em: {out_path}")

    if failed:
        print(f"\n[erro] exportações que falharam: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()