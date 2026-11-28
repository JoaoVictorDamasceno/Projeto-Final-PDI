"""
Variante do benchmark.py: lê TODAS as imagens de teste UMA vez (cv2.imread) antes
de medir e passa os arrays numpy (BGR) ao predict, em vez dos caminhos.
Assim o FPS não inclui leitura/decodificação de JPEG do disco.

Mesmo protocolo do benchmark.py: todas as imagens em cada rodada, várias rodadas
(média e desvio), uma passada completa de aquecimento descartada, sincronização da
GPU após cada chamada, latência média e p95, e clock/temperatura/potência da GPU.

Usa os mesmos pesos (.pt) e engines (.engine) do quant_manifest.json; não gera nada novo.

python src/evaluation/benchmark_mem.py \
    --quant-manifest results/checkpoints/<modo>/quant_manifest.json \
    --data data/processed/<modo>/data.yaml \
    --out results/tables/<modo>/table1_mem.csv \
    --test-images-dir data/processed/<modo>/images/test \
    --rounds 5 --skip-metrics
"""

import argparse
import gc
import json
import time
from pathlib import Path

# O log tem de ser instalado antes de importar o ultralytics, para os avisos dele irem ao arquivo.
from benchmark_common import (DRIFT_WARN_PCT, FPS_THRESHOLD, ROOT, evaluate_metrics,
                             gpu_snapshot, measure_fps, parse_model_key,
                             print_versions, setup_log)

LOG_PATH = setup_log("benchmark_mem")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

def load_images(images_dir: str):
    paths = sorted(p for p in Path(images_dir).glob("*.*") if p.is_file())
    arrays = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[aviso] não consegui ler {p}, ignorando")
            continue
        arrays.append(img)
    return arrays


def main():
    parser = argparse.ArgumentParser(description="Benchmark FPS (imagens em memória) + métricas")
    parser.add_argument("--quant-manifest", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--rounds", type=int, default=5,
                        help="rodadas medidas; cada rodada passa por todas as imagens de teste")
    parser.add_argument("--warmup-rounds", type=int, default=1,
                        help="passadas completas descartadas antes de medir")
    parser.add_argument("--warmup-calls", type=int, default=10,
                        help="chamadas iniciais descartadas (inicialização do modelo)")
    parser.add_argument("--n-runs", type=int, default=None,
                        help="OBSOLETO: ignorado (mantido só para não quebrar chamadas antigas)")
    parser.add_argument("--device", default="0", help="id da GPU de inferência")
    parser.add_argument("--test-images-dir", required=True)
    parser.add_argument("--skip-metrics", action="store_true",
                        help="mede só o FPS (não roda model.val); colunas de acurácia ficam vazias")
    parser.add_argument("--log-dir", default=str(ROOT / "results" / "logs"),
                        help="pasta onde o log desta execução é salvo")
    args = parser.parse_args()

    if args.n_runs is not None:
        print("[aviso] --n-runs foi substituído por --rounds (todas as imagens por rodada); ignorado.")
    print_versions(ultralytics, torch)

    with open(args.quant_manifest) as f:
        quant_manifest = json.load(f)

    t0 = time.perf_counter()
    test_images = load_images(args.test_images_dir)
    if not test_images:
        raise SystemExit(f"nenhuma imagem de teste em {args.test_images_dir}")
    mem_mb = sum(im.nbytes for im in test_images) / 1e6
    print(f"{len(test_images)} imagens carregadas em memória "
          f"({mem_mb:.0f} MB) em {time.perf_counter() - t0:.1f}s; "
          f"{args.rounds} rodadas medidas + {args.warmup_rounds} de aquecimento por modelo")

    rows = []
    for model_key, paths in quant_manifest.items():
        arch_display, variant_display = parse_model_key(model_key)

        for label, weights_path in [("Base (FP32)", paths["base_fp32_pt"]), ("FP16", paths["fp16_engine"])]:
            print(f"\n=== avaliando {arch_display} {variant_display} [{label}] ===")
            model = YOLO(weights_path)

            res = measure_fps(model, test_images, torch, np, imgsz=args.imgsz,
                              warmup_calls=args.warmup_calls, warmup_rounds=args.warmup_rounds,
                              rounds=args.rounds, device=args.device)
            clock, temp, power = gpu_snapshot(args.device)
            cv_pct = 100.0 * res["std"] / res["mean"] if res["mean"] else float("nan")
            print(f"FPS (em memória): {res['mean']:.1f} ± {res['std']:.1f} "
                  f"[{res['min']:.1f}, {res['max']:.1f}]  p95={res['lat_p95_ms']:.1f} ms  "
                  f"GPU: {clock:.0f} MHz, {temp:.0f} °C, {power:.0f} W")
            print("FPS por rodada: " + ", ".join(f"{x:.1f}" for x in res["per_round"]))
            if cv_pct > DRIFT_WARN_PCT:
                print(f"[aviso] variação entre rodadas de {cv_pct:.1f}% (> {DRIFT_WARN_PCT:.0f}%): "
                      "possível limitação térmica/energia ou carga externa. Não use estes números.")

            if args.skip_metrics:
                precision = recall = map50 = float("nan")
            else:
                precision, recall, map50 = evaluate_metrics(model, args.data, imgsz=args.imgsz, device=args.device)

            # Colunas originais na mesma ordem; as novas ficam no fim para não quebrar leitores do CSV.
            rows.append({
                "Variante": variant_display,
                "Modelo": arch_display,
                "Quantizacao": label,
                "FPS": round(res["mean"], 1),
                "Precisao": round(precision, 3),
                "Recall": round(recall, 3),
                "mAP@0.5": round(map50, 3),
                "Tempo_Real (>=60 FPS)": "Sim" if res["mean"] >= FPS_THRESHOLD else "Não",
                "FPS_desvio": round(res["std"], 2),
                "FPS_min": round(res["min"], 1),
                "FPS_max": round(res["max"], 1),
                "FPS_por_rodada": ";".join(f"{x:.1f}" for x in res["per_round"]),
                "Lat_media_ms": round(res["lat_mean_ms"], 2),
                "Lat_p95_ms": round(res["lat_p95_ms"], 2),
                "N_imagens": len(test_images),
                "Rodadas": args.rounds,
                "GPU_clock_MHz": clock,
                "GPU_temp_C": temp,
                "GPU_potencia_W": power,
            })

            # Libera a VRAM antes da próxima configuração (relevante em GPUs de 6 GB).
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"\nresultados salvos em: {args.out}")
    print(df.to_string(index=False))
    print(f"\nlog desta execução: {LOG_PATH}")


if __name__ == "__main__":
    main()
