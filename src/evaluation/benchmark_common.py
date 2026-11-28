"""Rotinas compartilhadas pelos benchmarks em disco e em memória."""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FPS_THRESHOLD = 60
DRIFT_WARN_PCT = 5.0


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


def setup_log(prefix):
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


def print_versions(ultralytics, torch):
    print(f"[versões] ultralytics={ultralytics.__version__} torch={torch.__version__}")
    try:
        import tensorrt
        print(f"[versões] tensorrt={tensorrt.__version__}")
    except Exception:
        print("[versões] tensorrt não importável neste ambiente")


def sync_gpu(device, torch):
    device = str(device)
    if device == "cpu" or not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize(int(device) if device.isdigit() else device)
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
        return tuple(float(value) for value in out.strip().splitlines()[0].split(","))
    except Exception:
        return nan


def measure_fps(model, images, torch, np, imgsz=640, warmup_calls=10,
                warmup_rounds=1, rounds=5, device="0"):
    for _ in range(warmup_calls):
        model.predict(images[0], imgsz=imgsz, verbose=False, device=device)
    sync_gpu(device, torch)

    # A passada completa aquece o modelo e, no benchmark em disco, o cache de I/O.
    for _ in range(warmup_rounds):
        for image in images:
            model.predict(image, imgsz=imgsz, verbose=False, device=device)
    sync_gpu(device, torch)

    fps_rounds, latencies_ms = [], []
    for _ in range(rounds):
        times = []
        sync_gpu(device, torch)
        for image in images:
            start = time.perf_counter()
            model.predict(image, imgsz=imgsz, verbose=False, device=device)
            sync_gpu(device, torch)
            times.append(time.perf_counter() - start)
        fps_rounds.append(len(images) / sum(times))
        latencies_ms.extend(value * 1000.0 for value in times)

    fps_values = np.array(fps_rounds)
    return {
        "mean": float(fps_values.mean()),
        "std": float(fps_values.std(ddof=1)) if len(fps_values) > 1 else 0.0,
        "min": float(fps_values.min()),
        "max": float(fps_values.max()),
        "per_round": fps_rounds,
        "lat_mean_ms": float(np.mean(latencies_ms)),
        "lat_p95_ms": float(np.percentile(latencies_ms, 95)),
    }


def evaluate_metrics(model, data_yaml, imgsz=640, device="0"):
    metrics = model.val(data=data_yaml, imgsz=imgsz, split="test", device=device, verbose=False)
    return float(metrics.box.mp), float(metrics.box.mr), float(metrics.box.map50)


def parse_model_key(model_key):
    arch_raw, variant_raw = model_key.split("_")
    arch_display = arch_raw.replace("yolov", "YOLOv")
    variant_display = {"n": "Nano (n)", "m": "Medium (m)", "xl": "Extra-large (xl)"}.get(
        variant_raw, variant_raw)
    return arch_display, variant_display
