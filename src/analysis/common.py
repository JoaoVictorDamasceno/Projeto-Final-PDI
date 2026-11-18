"""
Núcleo da análise de predições (somente leitura): IoU, pareamento, AP e leitura do dump.

O cálculo de AP replica o do Ultralytics 8.4.215 (ultralytics/engine/validator.py,
match_predictions, e ultralytics/utils/metrics.py, compute_ap e ap_per_class):
    - detecções em ordem decrescente de confiança; cada uma toma o alvo livre de maior IoU
      em cada limiar de IoU (0,50 a 0,95, passo 0,05);
    - AP com interpolação de 101 pontos; P e R no ponto de melhor F1 (curva suavizada).
Versões antigas do Ultralytics pareiam de outro modo (por IoU, não por confiança); a
diferença é pequena, mas por isso o dump registra a versão usada. A conferência contra o
código real está em selftest_metrics.py.

Formato do dump (uma pasta por modelo, um .jsonl por split, uma linha por imagem):
    {"image", "source", "split", "group", "width", "height",
     "gt": [[x1,y1,x2,y2], ...], "pred": [[x1,y1,x2,y2,conf], ...]}   (pixels da imagem original)
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
SOURCES = ("hyperkvasir", "cvcclinicdb", "etislarib")
EPS = 1e-16
_AP_X = np.linspace(0, 1, 101)
_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# ---------------------------------------------------------------- geometria e pareamento

def box_iou(a: np.ndarray, b: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    # (N,4) x (M,4) -> (N,M), caixas xyxy
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + eps)


def match_image(pred: np.ndarray, gt: np.ndarray, thresholds: np.ndarray = IOU_THRESHOLDS) -> np.ndarray:
    # pred (N,5) já em ordem decrescente de confiança; retorna correct (N, T) bool
    thresholds = np.asarray(thresholds, dtype=np.float64)
    correct = np.zeros((len(pred), len(thresholds)), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return correct
    iou = box_iou(gt, pred[:, :4])  # (M gt, N pred)
    matched = np.zeros((iou.shape[0], len(thresholds)), dtype=bool)
    cols = np.arange(len(thresholds))
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        correct[j] = available[k, cols] >= thresholds
        matched[k, cols] |= correct[j]
    return correct


def match_with_ids(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    # Mesmo pareamento de match_image para UM limiar, devolvendo também qual alvo cada detecção
    # tomou (-1 = nenhum). Usado pela análise de erros. pred em ordem decrescente de confiança.
    correct = np.zeros(len(pred), dtype=bool)
    gt_of = np.full(len(pred), -1, dtype=int)
    if len(pred) == 0 or len(gt) == 0:
        return correct, gt_of
    iou = box_iou(gt, pred[:, :4])
    matched = np.zeros(iou.shape[0], dtype=bool)
    for j in np.flatnonzero((iou >= thr).any(0)):
        available = np.where(matched, 0, iou[:, j])
        k = int(available.argmax())
        if available[k] >= thr:
            correct[j], gt_of[j], matched[k] = True, k, True
    return correct, gt_of


# ---------------------------------------------------------------- AP

def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    return float(_TRAPZ(np.interp(_AP_X, mrec, mpre), _AP_X))


def _smooth(y: np.ndarray, f: float = 0.05) -> np.ndarray:
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def ap_at(conf: np.ndarray, tp_col: np.ndarray, n_gt: int) -> float:
    # AP de uma coluna de tp (um limiar de IoU); caminho rápido usado no bootstrap
    if n_gt == 0 or len(conf) == 0:
        return 0.0
    order = np.argsort(-conf, kind="stable")
    tp_col = tp_col[order].astype(np.float64)
    tpc = tp_col.cumsum()
    fpc = (1 - tp_col).cumsum()
    return compute_ap(tpc / (n_gt + EPS), tpc / (tpc + fpc))


def evaluate(conf: np.ndarray, tp: np.ndarray, n_gt: int) -> dict:
    # Equivalente a ap_per_class com uma só classe. tp: (N, T) bool.
    n_thr = tp.shape[1]
    out = {"ap_by_iou": np.zeros(n_thr), "ap50": 0.0, "ap50_95": 0.0,
           "p": 0.0, "r": 0.0, "f1": 0.0, "conf_best_f1": 0.0, "n_pred": int(len(conf)), "n_gt": int(n_gt)}
    if n_gt == 0 or len(conf) == 0:
        return out
    order = np.argsort(-conf, kind="stable")
    conf, tp = conf[order], tp[order].astype(np.float64)
    tpc, fpc = tp.cumsum(0), (1 - tp).cumsum(0)
    recall = tpc / (n_gt + EPS)
    precision = tpc / (tpc + fpc)
    x = np.linspace(0, 1, 1000)
    r_curve = np.interp(-x, -conf, recall[:, 0], left=0)
    p_curve = np.interp(-x, -conf, precision[:, 0], left=1)
    for j in range(n_thr):
        out["ap_by_iou"][j] = compute_ap(recall[:, j], precision[:, j])
    f1_curve = 2 * p_curve * r_curve / (p_curve + r_curve + EPS)
    i = int(_smooth(f1_curve, 0.1).argmax())
    out.update(ap50=float(out["ap_by_iou"][0]), ap50_95=float(out["ap_by_iou"].mean()),
               p=float(p_curve[i]), r=float(r_curve[i]), f1=float(f1_curve[i]), conf_best_f1=float(x[i]))
    return out


# ---------------------------------------------------------------- dump

@dataclass
class Prepared:
    # uma imagem com o pareamento já feito, para um piso de confiança
    record: dict
    source: str
    group: str
    conf: np.ndarray      # (N,) decrescente
    tp: np.ndarray        # (N, T) bool
    n_gt: int


def prepare(records: list[dict], conf_min: float = 0.0,
            thresholds: np.ndarray = IOU_THRESHOLDS) -> list[Prepared]:
    out = []
    for rec in records:
        pred = np.asarray(rec["pred"], dtype=np.float64).reshape(-1, 5)
        pred = pred[pred[:, 4] >= conf_min]
        pred = pred[np.argsort(-pred[:, 4], kind="stable")]
        gt = np.asarray(rec["gt"], dtype=np.float64).reshape(-1, 4)
        group = rec.get("group") or rec["image"]
        if group == "n/d":
            group = rec["image"]  # sem grupo conhecido: a imagem é o próprio grupo
        out.append(Prepared(rec, rec["source"], group, pred[:, 4].copy(),
                            match_image(pred, gt, thresholds), len(gt)))
    return out


def stack(items: list[Prepared]) -> tuple[np.ndarray, np.ndarray, int]:
    n_thr = items[0].tp.shape[1] if items else len(IOU_THRESHOLDS)
    conf = np.concatenate([p.conf for p in items]) if items else np.zeros(0)
    tp = np.concatenate([p.tp for p in items]) if items else np.zeros((0, n_thr), bool)
    return conf, tp, sum(p.n_gt for p in items)


def evaluate_items(items: list[Prepared]) -> dict:
    conf, tp, n_gt = stack(items)
    res = evaluate(conf, tp, n_gt)
    res["n_images"] = len(items)
    return res


def counts_at(records: list[dict], conf: float, iou: float = 0.5) -> dict:
    # Contagem TP/FP/FN com limiar fixo de confiança (como o artigo descreve P e R).
    # Pareia de novo só com as detecções acima do limiar.
    items = prepare(records, conf_min=conf, thresholds=np.array([iou]))
    tp = sum(int(p.tp[:, 0].sum()) for p in items)
    n_pred = sum(len(p.conf) for p in items)
    n_gt = sum(p.n_gt for p in items)
    fp, fn = n_pred - tp, n_gt - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    ap50 = evaluate_items(items)["ap50"]  # AP50 só com as detecções acima do limiar
    return {"conf": conf, "tp": tp, "fp": fp, "fn": fn, "p": p, "r": r, "f1": f1, "ap50": ap50}


def load_dump(dump_dir: Path, split: str) -> list[dict]:
    path = Path(dump_dir) / f"{split}.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_meta(dump_dir: Path) -> dict:
    return json.loads((Path(dump_dir) / "meta.json").read_text(encoding="utf-8"))


def list_dumps(root: Path) -> list[Path]:
    return sorted(p.parent for p in Path(root).glob("*/meta.json"))


def available_splits(dump_dir: Path) -> list[str]:
    return [s for s in ("train", "val", "test") if (Path(dump_dir) / f"{s}.jsonl").exists()]