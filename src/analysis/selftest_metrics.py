"""
Autoteste do núcleo de métricas (common.py) contra o código REAL do Ultralytics instalado.

Lê o texto de ultralytics/engine/validator.py (match_predictions) e de
ultralytics/utils/metrics.py (compute_ap, smooth, ap_per_class), executa essas funções com
numpy (sem precisar de torch) e compara com as de common.py em dados sintéticos. Também
consegue gerar um dump sintético para exercitar analyze_metrics.py e error_analysis.py.

Uso:
    python src/analysis/selftest_metrics.py                       # usa o ultralytics instalado
    python src/analysis/selftest_metrics.py --source-dir /caminho # pasta que contém ultralytics/
    python src/analysis/selftest_metrics.py --make-dump results/analise/predicoes_sintetico/demo

Sai com código 1 se algum teste falhar. Se a versão do Ultralytics for outra que a 8.4.215,
uma diferença aqui indica que o pareamento mudou entre versões (é informação, não bug do dump).
"""

import argparse
import ast
import importlib.util
import json
import sys
import textwrap
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402


class _T:
    # mínimo de um tensor para as funções do Ultralytics rodarem só com numpy
    def __init__(self, a):
        self.a = np.asarray(a)
        self.shape = self.a.shape

    def __mul__(self, o):
        return _T(self.a * o)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def find_source(source_dir: str | None) -> Path:
    if source_dir:
        root = Path(source_dir) / "ultralytics"
    else:
        spec = importlib.util.find_spec("ultralytics")
        if spec is None or not spec.submodule_search_locations:
            raise SystemExit("ultralytics não encontrado; use --source-dir")
        root = Path(list(spec.submodule_search_locations)[0])
    if not (root / "utils" / "metrics.py").exists():
        raise SystemExit(f"metrics.py não encontrado em {root}")
    return root


def _functions(path: Path, names: set[str]) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    out = {}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            seg = ast.get_source_segment(text, node)
            out[node.name] = textwrap.dedent(" " * node.col_offset + seg)  # o 1º trecho vem sem recuo
    return out


def load_reference(root: Path) -> dict:
    ns = {"np": np, "Path": Path, "_AP_X": np.linspace(0, 1, 101),
          "_TRAPZ": np.trapezoid if hasattr(np, "trapezoid") else np.trapz,
          "torch": types.SimpleNamespace(Tensor=object, from_numpy=lambda x: x),
          "linear_sum_assignment": None}
    funcs = _functions(root / "utils" / "metrics.py", {"smooth", "compute_ap", "ap_per_class"})
    funcs.update(_functions(root / "engine" / "validator.py", {"match_predictions"}))
    missing = {"smooth", "compute_ap", "ap_per_class", "match_predictions"} - set(funcs)
    if missing:
        raise SystemExit(f"funções não encontradas no Ultralytics instalado: {sorted(missing)}")
    for name in ("smooth", "compute_ap", "ap_per_class", "match_predictions"):
        exec(funcs[name], ns)  # noqa: S102 - código do próprio pacote, só leitura
    return ns


def synthetic_records(rng: np.random.Generator, n_images: int = 60) -> list[dict]:
    recs = []
    for i in range(n_images):
        w, h = int(rng.integers(300, 600)), int(rng.integers(300, 600))
        n_gt = int(rng.choice([1, 1, 1, 2, 3]))
        gts = []
        for _ in range(n_gt):
            bw, bh = rng.uniform(0.1, 0.4) * w, rng.uniform(0.1, 0.4) * h
            x1, y1 = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
            gts.append([x1, y1, x1 + bw, y1 + bh])
        preds = []
        for g in gts:  # detecções boas, médias e ruins para cada alvo
            for jitter, conf_hi in ((0.02, 0.95), (0.12, 0.6), (0.3, 0.2)):
                if rng.random() < 0.8:
                    d = rng.normal(0, jitter * np.array([w, h, w, h]) * 0.3)
                    preds.append(list(np.array(g) + d) + [float(np.clip(rng.normal(conf_hi, 0.15), 0.001, 0.999)) + rng.random() * 1e-4])
        for _ in range(int(rng.integers(0, 6))):  # falsos positivos
            bw, bh = rng.uniform(0.05, 0.3) * w, rng.uniform(0.05, 0.3) * h
            x1, y1 = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
            preds.append([x1, y1, x1 + bw, y1 + bh, float(rng.uniform(0.001, 0.5))])
        source = common.SOURCES[i % 3] if i % 5 else "cvcclinicdb"
        recs.append({"image": f"{source}_{i}.png", "source": source, "split": "test",
                     "group": f"g{i // 3}", "width": w, "height": h,
                     "gt": [[round(v, 3) for v in g] for g in gts],
                     "pred": [[round(v, 3) for v in p[:4]] + [round(p[4], 9)] for p in preds]})
    return recs


def run_tests(root: Path) -> int:
    ref = load_reference(root)
    rng = np.random.default_rng(123)
    failures = 0

    def check(ok: bool, name: str, detail: str = ""):
        nonlocal failures
        print(f"[{'OK   ' if ok else 'FALHA'}] {name}" + (f" — {detail}" if detail and not ok else ""))
        failures += 0 if ok else 1

    # 1) pareamento imagem a imagem
    bad, total = 0, 0
    fake_self = types.SimpleNamespace(iouv=_T(common.IOU_THRESHOLDS))
    for trial in range(40):
        recs = synthetic_records(rng, 25)
        for r in recs:
            pred = np.array(r["pred"], dtype=np.float64).reshape(-1, 5)
            pred = pred[np.argsort(-pred[:, 4], kind="stable")]
            gt = np.array(r["gt"], dtype=np.float64).reshape(-1, 4)
            mine = common.match_image(pred, gt)
            if len(pred) and len(gt):
                iou = _T(common.box_iou(gt, pred[:, :4]))
                theirs = ref["match_predictions"](fake_self, np.zeros(len(pred)), np.zeros(len(gt)), iou)
                bad += int((mine != theirs).any())
            total += 1
    check(bad == 0, f"pareamento idêntico ao do Ultralytics em {total} imagens", f"{bad} diferentes")

    same = 0
    for r in synthetic_records(rng, 200):
        pred = np.array(r["pred"], dtype=np.float64).reshape(-1, 5)
        pred = pred[np.argsort(-pred[:, 4], kind="stable")]
        gt = np.array(r["gt"], dtype=np.float64).reshape(-1, 4)
        same += int(np.array_equal(common.match_with_ids(pred, gt, 0.5)[0], common.match_image(pred, gt)[:, 0]))
    check(same == 200, "match_with_ids igual a match_image no limiar 0,5", f"{200 - same} diferentes")

    # 2) AP, P, R no ponto de melhor F1
    worst_ap, worst_pr = 0.0, 0.0
    for trial in range(15):
        recs = synthetic_records(rng, 80)
        items = common.prepare(recs)
        conf, tp, n_gt = common.stack(items)
        mine = common.evaluate(conf, tp, n_gt)
        _, _, p, r, _, ap, *_ = ref["ap_per_class"](tp.astype(bool), conf, np.zeros(len(conf)), np.zeros(n_gt))
        worst_ap = max(worst_ap, float(np.abs(ap[0] - mine["ap_by_iou"]).max()))
        worst_pr = max(worst_pr, abs(float(p[0]) - mine["p"]), abs(float(r[0]) - mine["r"]))
    check(worst_ap < 1e-9, "AP (10 limiares de IoU) idêntico ao ap_per_class", f"maior diferença {worst_ap:.2e}")
    check(worst_pr < 1e-9, "P e R no melhor F1 idênticos ao ap_per_class", f"maior diferença {worst_pr:.2e}")

    # 3) casos de borda
    check(common.evaluate(np.zeros(0), np.zeros((0, 10), bool), 3)["ap50"] == 0.0, "sem detecções: AP = 0")
    perfect = [{"image": "a.png", "source": "etislarib", "split": "test", "group": "g", "width": 100,
                "height": 100, "gt": [[10, 10, 50, 50]], "pred": [[10, 10, 50, 50, 0.9]]}]
    # o compute_ap do Ultralytics dá 0,995 (e não 1) para uma predição perfeita; a referência decide
    items = common.prepare(perfect)
    conf, tp, n_gt = common.stack(items)
    _, _, _, _, _, ap_ref, *_ = ref["ap_per_class"](tp.astype(bool), conf, np.zeros(len(conf)), np.zeros(n_gt))
    check(abs(common.evaluate_items(items)["ap50"] - float(ap_ref[0, 0])) < 1e-12 and ap_ref[0, 0] > 0.99,
          "predição perfeita: AP50 igual ao da referência (≈ 0,995)")
    c = common.counts_at(perfect, 0.5)
    check((c["tp"], c["fp"], c["fn"]) == (1, 0, 0), "contagem TP/FP/FN da predição perfeita")
    check(common.counts_at(perfect, 0.95)["fn"] == 1, "limiar acima da confiança: vira falso negativo")
    return failures


def make_dump(out_dir: Path, seed: int = 7) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for split, n in (("val", 60), ("test", 90)):
        recs = synthetic_records(rng, n)
        for r in recs:
            r["split"] = split
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    meta = {"tag": out_dir.name, "sintetico": True, "weights": "sintetico", "split_mode": "random",
            "split_seed": 42, "data_dir": "", "conf": 0.001, "iou": 0.7}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"dump sintético em {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Autoteste do núcleo de métricas")
    parser.add_argument("--source-dir", default=None,
                        help="pasta que contém ultralytics/ (padrão: o pacote instalado)")
    parser.add_argument("--make-dump", default=None, help="gera um dump sintético nessa pasta e sai")
    args = parser.parse_args()
    if args.make_dump:
        make_dump(Path(args.make_dump))
        return
    root = find_source(args.source_dir)
    print(f"Referência: {root}")
    failures = run_tests(root)
    print("\nTudo certo." if not failures else f"\n{failures} teste(s) falharam.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()