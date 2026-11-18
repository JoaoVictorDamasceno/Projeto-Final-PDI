"""
Roda cada .pt UMA vez sobre as imagens de val/teste de um dataset processado e grava, por
imagem, as caixas previstas (confiança muito baixa) e as verdadeiras. Daí em diante tudo sai
dessa tabela, sem rodar modelo de novo (analyze_metrics.py e error_analysis.py).

Somente leitura sobre dados e pesos; escreve só em --out (padrão results/analise/predicoes):

    <out>/<tag>/val.jsonl, test.jsonl   uma linha por imagem (formato em common.py)
    <out>/<tag>/meta.json               versões, dispositivo, hash dos pesos, parâmetros, sanidade

Teste de sanidade (ligado por padrão): para cada split roda o model.val() do Ultralytics com os
mesmos parâmetros e compara o AP50 dele com o AP50 recalculado a partir do dump. Se a diferença
passar de --sanity-tol, o script sai com código 1 e o resto da análise não deve ser usado.
Com --expect TAG=VALOR também compara o AP50 do val() do teste com um número de referência
(por exemplo o da tabela do colega). Sem GPU, use --device cpu (181 imagens nano é viável).

Uso:
    python src/analysis/predict_dump.py \
        --weights results/checkpoints/baseline/yolov8_n_base/weights/best.pt \
        --data-dir data/processed/baseline --device cpu \
        --expect baseline__yolov8_n_base=0.940

requer: pip install ultralytics
"""

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".bmp"}
SPLIT_INFO = "split_info.json"
SPLIT_MANIFEST = "split_manifest.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_tag(weights: Path) -> str:
    # .../<pasta dos checkpoints>/<run>/weights/best.pt -> "<pasta>__<run>"
    w = weights.resolve()
    if w.parent.name == "weights" and len(w.parents) >= 3:
        return f"{w.parents[2].name}__{w.parents[1].name}"
    return w.stem


def read_training_info(weights: Path) -> dict:
    # Lê o que o treino gravou ao lado dos pesos: args.yaml (semente, aumentos e padrões que o
    # Ultralytics realmente usou) e training_env*.json (versões). Tudo opcional.
    import re
    w = weights.resolve()
    info = {"arch": None, "train_seed": None, "treino_args": None, "training_env": None,
            "args_yaml_encontrado": False}
    run_dir = w.parents[1] if w.parent.name == "weights" and len(w.parents) >= 2 else None
    m = re.match(r"^(yolov\d+)_(\w+?)_base(?:_s(\d+))?$", run_dir.name) if run_dir else None
    if m:  # train_yolo.py: <arch>_<variante>_base[_s<seed>]
        info["arch"] = f"{m.group(1)}_{m.group(2)}"
        info["train_seed"] = int(m.group(3)) if m.group(3) else 42
    if run_dir and (run_dir / "args.yaml").exists():
        import yaml
        args_yaml = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8")) or {}
        info.update(treino_args=args_yaml, args_yaml_encontrado=True)
        if "seed" in args_yaml:
            info["train_seed"] = int(args_yaml["seed"])  # o arquivo manda sobre o nome da pasta
    if run_dir and len(w.parents) >= 3:
        seed = info["train_seed"]
        env = w.parents[2] / ("training_env.json" if seed in (None, 42) else f"training_env_s{seed}.json")
        if env.exists():
            info["training_env"] = json.loads(env.read_text(encoding="utf-8"))
    return info


def read_groups(data_dir: Path) -> dict[str, str]:
    path = data_dir / SPLIT_MANIFEST
    if not path.exists():
        return {}
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return {r["imagem"]: r["grupo"] for r in csv.DictReader(f)}


def read_gt(label_path: Path, width: int, height: int) -> list[list[float]]:
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        _, cx, cy, bw, bh = map(float, line.split()[:5])
        boxes.append([round((cx - bw / 2) * width, 3), round((cy - bh / 2) * height, 3),
                      round((cx + bw / 2) * width, 3), round((cy + bh / 2) * height, 3)])
    return boxes


def predict_split(model, data_dir: Path, split: str, groups: dict[str, str], args) -> list[dict]:
    paths = sorted(p for p in (data_dir / "images" / split).glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise SystemExit(f"nenhuma imagem em {data_dir / 'images' / split}")
    records = []
    for i in range(0, len(paths), args.batch):
        chunk = paths[i:i + args.batch]
        results = model.predict([str(p) for p in chunk], conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                                device=args.device, max_det=args.max_det, batch=args.batch,
                                half=False, augment=False, verbose=False)
        for path, res in zip(chunk, results):
            h, w = res.orig_shape
            xyxy = res.boxes.xyxy.cpu().numpy()
            conf = res.boxes.conf.cpu().numpy()
            order = np.argsort(-conf, kind="stable")
            preds = [[round(float(v), 3) for v in xyxy[k]] + [round(float(conf[k]), 6)] for k in order]
            records.append({
                "image": path.name, "source": path.stem.split("_", 1)[0], "split": split,
                "group": groups.get(path.name, "n/d"), "width": int(w), "height": int(h),
                "gt": read_gt(data_dir / "labels" / split / f"{path.stem}.txt", w, h), "pred": preds})
    return records


def sanity_check(model, data_yaml: Path, split: str, records: list[dict], args) -> dict:
    m = model.val(data=str(data_yaml), split=split, imgsz=args.imgsz, device=args.device, batch=args.batch,
                  conf=args.conf, iou=args.iou, max_det=args.max_det, plots=False, verbose=False)
    ult = {"map50": float(m.box.map50), "map50_95": float(m.box.map),
           "p": float(m.box.mp), "r": float(m.box.mr)}
    mine = common.evaluate_items(common.prepare(records))
    diff = mine["ap50"] - ult["map50"]
    return {"ultralytics_val": ult,
            "recalculado": {"map50": mine["ap50"], "map50_95": mine["ap50_95"], "p": mine["p"], "r": mine["r"]},
            "diff_map50": diff, "ok": abs(diff) <= args.sanity_tol, "tol": args.sanity_tol}


def main():
    parser = argparse.ArgumentParser(description="Dump de predições por imagem")
    parser.add_argument("--weights", nargs="+", required=True, help="um ou mais best.pt")
    parser.add_argument("--data-dir", required=True,
                        help="pasta processada (images/, labels/, data.yaml), ex.: data/processed/baseline")
    parser.add_argument("--data-yaml", default=None, help="padrão: <data-dir>/data.yaml (só para o model.val)")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--out", default="results/analise/predicoes")
    parser.add_argument("--tags", nargs="+", default=None,
                        help="nome de cada modelo (padrão: <pasta dos checkpoints>__<run>)")
    parser.add_argument("--device", default="cpu", help="'cpu' ou id da GPU")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001, help="piso de confiança (padrão do val do Ultralytics)")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU da NMS (padrão do val do Ultralytics)")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--no-sanity", action="store_true", help="pula a comparação com model.val()")
    parser.add_argument("--sanity-tol", type=float, default=0.01,
                        help="diferença máxima aceita entre o AP50 do val() e o recalculado")
    parser.add_argument("--expect", action="append", default=[], metavar="TAG=VALOR",
                        help="AP50 de referência do teste (ex.: o da tabela do colega); repetível")
    parser.add_argument("--expect-tol", type=float, default=0.003)
    args = parser.parse_args()

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit(f"{e}. Instale com: pip install ultralytics")

    data_dir = Path(args.data_dir)
    data_yaml = Path(args.data_yaml) if args.data_yaml else data_dir / "data.yaml"
    weights = [Path(w) for w in args.weights]
    tags = args.tags or [derive_tag(w) for w in weights]
    if len(tags) != len(weights):
        raise SystemExit("--tags precisa ter um nome por arquivo de pesos")
    if len(set(tags)) != len(tags):
        raise SystemExit(f"tags repetidas: {tags}; use --tags para nomear cada modelo")
    expect = {}
    for item in args.expect:
        tag, _, value = item.partition("=")
        expect[tag] = float(value)

    info_path = data_dir / SPLIT_INFO
    split_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    groups = read_groups(data_dir)
    device_name = (torch.cuda.get_device_name(int(args.device))
                   if torch.cuda.is_available() and str(args.device).isdigit() else str(args.device))
    failures = 0

    for w, tag in zip(weights, tags):
        print(f"\n=== {tag} ({w}) ===")
        if not w.exists():
            print(f"[erro] pesos não encontrados: {w}")
            failures += 1
            continue
        model = YOLO(str(w))
        out_dir = Path(args.out) / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "tag": tag, "weights": str(w.resolve()), "weights_sha256": sha256_file(w),
            "data_dir": str(data_dir.resolve()), "data_yaml": str(data_yaml),
            "split_mode": split_info.get("split_mode", "random"), "split_seed": split_info.get("split_seed", 42),
            "split_info_presente": bool(split_info),
            "manifesto_sha256": sha256_file(data_dir / SPLIT_MANIFEST) if (data_dir / SPLIT_MANIFEST).exists() else None,
            "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz, "max_det": args.max_det,
            "device": device_name, "ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "numpy": np.__version__, "opencv": cv2.__version__, "python": platform.python_version(),
            "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_imagens": {}, "sanidade": {},
            **read_training_info(w),
        }
        if not meta["args_yaml_encontrado"]:
            print("  [aviso] args.yaml não encontrado ao lado dos pesos: aumentos de dados não ficam registrados e a semente de treino "
                  "vem só do nome da pasta (peça o args.yaml ao colega)")
        for split in args.splits:
            records = predict_split(model, data_dir, split, groups, args)
            meta["n_imagens"][split] = len(records)
            with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            mine = common.evaluate_items(common.prepare(records))
            print(f"  {split}: {len(records)} imagens, AP50 recalculado = {mine['ap50']:.4f}")

            if not args.no_sanity:
                s = sanity_check(model, data_yaml, split, records, args)
                meta["sanidade"][split] = s
                status = "OK   " if s["ok"] else "FALHA"
                print(f"  [{status}] {split}: AP50 do model.val = {s['ultralytics_val']['map50']:.4f}, "
                      f"recalculado = {s['recalculado']['map50']:.4f}, diferença {s['diff_map50']:+.4f} "
                      f"(tolerância {args.sanity_tol})")
                if not s["ok"]:
                    failures += 1
                if split == "test" and tag in expect:
                    ref_diff = s["ultralytics_val"]["map50"] - expect[tag]
                    ok = abs(ref_diff) <= args.expect_tol
                    meta["sanidade"]["test"]["referencia"] = {"esperado": expect[tag], "diff": ref_diff, "ok": ok}
                    print(f"  [{'OK   ' if ok else 'FALHA'}] AP50 do val no teste = "
                          f"{s['ultralytics_val']['map50']:.4f} contra a referência {expect[tag]:.4f} "
                          f"({ref_diff:+.4f}, tolerância {args.expect_tol})"
                          + ("" if ok else " — pesos ou pasta de teste podem não ser os mesmos"))
                    if not ok:
                        failures += 1
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  gravado em {out_dir}")

    if failures:
        print(f"\n{failures} verificação(ões) falharam: não use a análise sem entender a causa.")
        sys.exit(1)
    print("\nDump concluído.")


if __name__ == "__main__":
    main()