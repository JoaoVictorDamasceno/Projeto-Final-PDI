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
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class _Tee:
    def __init__(self, stream, logfile):
        self._stream, self._logfile = stream, logfile

    def write(self, text):
        self._stream.write(text)
        self._logfile.write(text)
        return len(text)

    def flush(self):
        self._stream.flush()
        self._logfile.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _setup_log(prefix):
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--log-dir", default=str(ROOT / "results" / "logs"))
    known, _ = pre.parse_known_args()
    log_dir = Path(known.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.log"
    logfile = open(path, "w", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, logfile)
    sys.stderr = _Tee(sys.__stderr__, logfile)
    return path


# O log tem de ser instalado antes de importar o ultralytics, para os avisos dele irem ao arquivo.
LOG_PATH = _setup_log("benchmark_mem")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

FPS_THRESHOLD = 60
DRIFT_WARN_PCT = 5.0


def print_versions():
    print(f"[versões] ultralytics={ultralytics.__version__} torch={torch.__version__}")
    try:
        import tensorrt
        print(f"[versões] tensorrt={tensorrt.__version__}")
    except Exception:
        print("[versões] tensorrt não importável neste ambiente")


def _sync(device):
    d = str(device)
    if d == "cpu" or not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize(int(d) if d.isdigit() else d)
    except Exception:
        torch.cuda.synchronize()


def gpu_snapshot(device="0"):
    nan = (float("nan"), float("nan"), float("nan"))
    try:
        cmd = ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw",
               "--format=csv,noheader,nounits"]
        if str(device).isdigit():
            cmd += ["-i", str(device)]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
        clock, temp, power = [float(x) for x in out.strip().splitlines()[0].split(",")]
        return clock, temp, power
    except Exception:
        return nan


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


def measure_fps(model: YOLO, images, imgsz=640, warmup_calls=10, warmup_rounds=1,
                rounds=5, device="0"):
    for _ in range(warmup_calls):
        model.predict(images[0], imgsz=imgsz, verbose=False, device=device)
    _sync(device)

    # Passadas completas descartadas: aquecem o modelo com todas as imagens, não só a primeira.
    for _ in range(warmup_rounds):
        for img in images:
            model.predict(img, imgsz=imgsz, verbose=False, device=device)
    _sync(device)

    fps_rounds, lat_ms = [], []
    for _ in range(rounds):
        times = []
        _sync(device)
        for img in images:
            t0 = time.perf_counter()
            model.predict(img, imgsz=imgsz, verbose=False, device=device)
            # Sincroniza após cada chamada para o tempo incluir todo o trabalho da GPU.
            _sync(device)
            times.append(time.perf_counter() - t0)
        # FPS da rodada = imagens / soma dos tempos por chamada (definição do artigo, Seção 3.4).
        fps_rounds.append(len(images) / sum(times))
        lat_ms.extend(t * 1000.0 for t in times)

    fps_arr = np.array(fps_rounds)
    return {
        "mean": float(fps_arr.mean()),
        "std": float(fps_arr.std(ddof=1)) if len(fps_arr) > 1 else 0.0,
        "min": float(fps_arr.min()),
        "max": float(fps_arr.max()),
        "per_round": fps_rounds,
        "lat_mean_ms": float(np.mean(lat_ms)),
        "lat_p95_ms": float(np.percentile(lat_ms, 95)),
    }


def evaluate_metrics(model: YOLO, data_yaml: str, imgsz=640, device="0"):
    metrics = model.val(data=data_yaml, imgsz=imgsz, split="test", device=device, verbose=False)
    return float(metrics.box.mp), float(metrics.box.mr), float(metrics.box.map50)


def parse_model_key(model_key: str):
    arch_raw, variant_raw = model_key.split("_")
    arch_display = arch_raw.replace("yolov", "YOLOv")
    variant_display = {"n": "Nano (n)", "m": "Medium (m)", "xl": "Extra-large (xl)"}.get(
        variant_raw, variant_raw)
    return arch_display, variant_display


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
    print_versions()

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

            res = measure_fps(model, test_images, imgsz=args.imgsz,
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