"""
Análise de erros por imagem (o que o professor pediu): em quais imagens o modelo erra e de que
tipo. Lê um dump de predict_dump.py; não roda modelo e não altera dados.

Com um limiar de confiança fixo (--conf; padrão: o de melhor F1 do próprio dump) e IoU >= --iou,
cada detecção e cada caixa verdadeira recebe um tipo:

    TP               detecção que acertou um alvo
    FP_fundo         detecção sem alvo por perto (IoU < --loc-iou com qualquer alvo)
    FP_localizacao   detecção em cima de um alvo, mas com IoU entre --loc-iou e --iou
    FP_duplicado     detecção com IoU >= --iou com um alvo que outra detecção já tomou
    FN_perdido       alvo sem nenhuma detecção sobre ele
    FN_localizacao   alvo que só tem detecção com IoU entre --loc-iou e --iou

Saída em <out> (padrão results/analise/erros/<tag>_<split>):
    erros_por_imagem.csv   uma linha por imagem: contagens por tipo, área relativa do alvo, nº de componentes
    erros_detalhe.csv      uma linha por detecção/alvo com tipo, confiança, IoU e tamanho
    resumo_erros.csv       por fonte, por nº de componentes (se houver máscaras) e por tamanho do alvo
    concentracao.csv       quanto dos erros as K piores imagens concentram (poucos casos difíceis?)
    top_erros/NN_<imagem>.jpg  caixas verdadeiras (verde), TP (ciano) e FP (vermelho) nas piores imagens
    erros_por_fonte.png    contagem de cada tipo de erro por fonte
    config.json            parâmetros efetivos

Número de componentes da máscara (candidato a explicar erro do CVC/ETIS) só sai se você passar
--raw-cvc e --raw-etis (as pastas originais dos datasets); sem elas a coluna fica vazia.

As causas de erro (pólipo pequeno, reflexo, borrão, rótulo duvidoso...) são hipóteses até alguém
olhar as imagens de top_erros/; o script só ordena e desenha.

Uso:
    python src/analysis/error_analysis.py \
        --dump results/analise/predicoes/baseline__yolov8_n_base --split test \
        --data-dir data/processed/baseline \
        --raw-cvc data/raw/CVC-ClinicDB --raw-etis data/raw/ETIS-LaribPolypDB
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

BINARY_THRESHOLD = 127
MIN_CONTOUR_AREA_PX = 2  # mesmo filtro do mask_to_bbox.py (modo projeto)
FP_TYPES = ("FP_fundo", "FP_localizacao", "FP_duplicado")
FN_TYPES = ("FN_perdido", "FN_localizacao")
ERROR_TYPES = FP_TYPES + FN_TYPES


def count_components(mask_path: Path | None) -> int | None:
    if mask_path is None or not mask_path.exists():
        return None
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    _, binary = cv2.threshold(mask, BINARY_THRESHOLD, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sum(1 for c in contours if cv2.contourArea(c) >= MIN_CONTOUR_AREA_PX)


def find_mask(image: str, source: str, raw_cvc: Path | None, raw_etis: Path | None) -> Path | None:
    stem = Path(image).stem.split("_", 1)[1]
    if source == "cvcclinicdb" and raw_cvc:
        d = raw_cvc / "PNG" / "Ground Truth"
    elif source == "etislarib" and raw_etis:
        d = raw_etis / "masks"
    else:
        return None
    hits = sorted(d.glob(f"{stem}.*")) if d.exists() else []
    return hits[0] if hits else None


def classify_image(rec: dict, conf: float, iou_thr: float, loc_iou: float) -> dict:
    pred = np.asarray(rec["pred"], dtype=np.float64).reshape(-1, 5)
    pred = pred[pred[:, 4] >= conf]
    pred = pred[np.argsort(-pred[:, 4], kind="stable")]
    gt = np.asarray(rec["gt"], dtype=np.float64).reshape(-1, 4)
    correct, gt_of = common.match_with_ids(pred, gt, iou_thr)
    iou = common.box_iou(pred[:, :4], gt) if len(pred) and len(gt) else np.zeros((len(pred), len(gt)))
    claimed = {int(k) for k in gt_of if k >= 0}

    pred_types, pred_iou = [], []
    for j in range(len(pred)):
        best = float(iou[j].max()) if iou.shape[1] else 0.0
        pred_iou.append(best)
        if correct[j]:
            pred_types.append("TP")
        elif best >= iou_thr:
            pred_types.append("FP_duplicado")
        elif best >= loc_iou:
            pred_types.append("FP_localizacao")
        else:
            pred_types.append("FP_fundo")

    gt_types, gt_iou = [], []
    for k in range(len(gt)):
        best = float(iou[:, k].max()) if len(pred) else 0.0
        gt_iou.append(best)
        if k in claimed:
            gt_types.append("TP")
        elif best >= loc_iou:
            gt_types.append("FN_localizacao")
        else:
            gt_types.append("FN_perdido")
    return {"pred": pred, "gt": gt, "pred_types": pred_types, "pred_iou": pred_iou,
            "gt_types": gt_types, "gt_iou": gt_iou}


def rel_area(box, width, height) -> float:
    return float((box[2] - box[0]) * (box[3] - box[1]) / (width * height))


def draw(image_path: Path, rec: dict, res: dict, out_path: Path) -> bool:
    img = cv2.imread(str(image_path))
    if img is None:
        return False
    for g, t in zip(res["gt"], res["gt_types"]):
        p1, p2 = (int(g[0]), int(g[1])), (int(g[2]), int(g[3]))
        cv2.rectangle(img, p1, p2, (0, 200, 0), 3)
        if t != "TP":
            cv2.putText(img, t, (p1[0], max(p1[1] - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
    for pr, t in zip(res["pred"], res["pred_types"]):
        color = (255, 200, 0) if t == "TP" else (0, 0, 255)
        p1, p2 = (int(pr[0]), int(pr[1])), (int(pr[2]), int(pr[3]))
        cv2.rectangle(img, p1, p2, color, 2)
        cv2.putText(img, f"{t} {pr[4]:.2f}", (p1[0], min(p2[1] + 16, img.shape[0] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    bar = np.zeros((26, img.shape[1], 3), np.uint8)
    cv2.putText(bar, f"{rec['image']}  verde=alvo  ciano=TP  vermelho=FP", (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(out_path), np.vstack([bar, img]))
    return True


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_error_types(path: Path, per_image: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sources = [s for s in common.SOURCES if any(r["fonte"] == s for r in per_image)]
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(sources))
    for t in ERROR_TYPES:
        vals = np.array([sum(r[t.lower()] for r in per_image if r["fonte"] == s) for s in sources], float)
        ax.bar(sources, vals, bottom=bottom, label=t)
        bottom += vals
    ax.set_ylabel("nº de erros")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def summarize(rows: list[dict], dim: str, key) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        k = key(r)
        if k is not None:
            groups[k].append(r)
    out = []
    for cat, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        tp, fp, fn = sum(r["tp"] for r in rs), sum(r["fp"] for r in rs), sum(r["fn"] for r in rs)
        out.append({"dimensao": dim, "categoria": cat, "n_imagens": len(rs), "n_alvos": sum(r["n_gt"] for r in rs),
                    "tp": tp, "fp": fp, "fn": fn,
                    "precisao": round(tp / (tp + fp), 4) if tp + fp else "",
                    "recall": round(tp / (tp + fn), 4) if tp + fn else "",
                    "imagens_com_erro": sum(1 for r in rs if r["n_erros"] > 0),
                    "frac_imagens_com_erro": round(sum(1 for r in rs if r["n_erros"] > 0) / len(rs), 4)})
    return out


def main():
    parser = argparse.ArgumentParser(description="Análise de erros por imagem")
    parser.add_argument("--dump", required=True, help="pasta do dump de um modelo (predict_dump.py)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--conf", default="bestf1",
                        help="limiar de confiança fixo, ou 'bestf1' (padrão: o do melhor F1 do dump)")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--loc-iou", type=float, default=0.1,
                        help="IoU mínimo para chamar de erro de localização (abaixo disso: fundo/perdido)")
    parser.add_argument("--data-dir", default=None, help="pasta processada, para achar as imagens (padrão: a do meta)")
    parser.add_argument("--raw-cvc", default=None, help="pasta original do CVC-ClinicDB (conta componentes da máscara)")
    parser.add_argument("--raw-etis", default=None, help="pasta original do ETIS-Larib (idem)")
    parser.add_argument("--top", type=int, default=24, help="nº de imagens desenhadas")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    dump = Path(args.dump)
    meta = common.read_meta(dump)
    tag = meta.get("tag", dump.name)
    records = common.load_dump(dump, args.split)
    data_dir = Path(args.data_dir or meta.get("data_dir") or ".")
    raw_cvc = Path(args.raw_cvc) if args.raw_cvc else None
    raw_etis = Path(args.raw_etis) if args.raw_etis else None
    out = Path(args.out) if args.out else Path("results/analise/erros") / f"{tag}_{args.split}"
    (out / "top_erros").mkdir(parents=True, exist_ok=True)

    if args.conf == "bestf1":
        conf = common.evaluate_items(common.prepare(records))["conf_best_f1"]
        print(f"limiar de confiança = {conf:.3f} (melhor F1 deste dump, {args.split})")
    else:
        conf = float(args.conf)
        print(f"limiar de confiança = {conf:.3f} (fixo)")

    results = [classify_image(r, conf, args.iou, args.loc_iou) for r in records]
    all_areas = [rel_area(g, r["width"], r["height"]) for r, res in zip(records, results) for g in res["gt"]]
    q1, q2 = (np.quantile(all_areas, [1 / 3, 2 / 3]) if all_areas else (0, 0))

    def size_bin(a: float) -> str:
        return "pequeno" if a <= q1 else "medio" if a <= q2 else "grande"

    per_image, detail, gt_rows = [], [], []
    for rec, res in zip(records, results):
        counts = {t: 0 for t in ("TP",) + ERROR_TYPES}
        for t in res["pred_types"]:
            counts[t] += 1
        for t in res["gt_types"]:
            if t != "TP":
                counts[t] += 1
        areas = [rel_area(g, rec["width"], rec["height"]) for g in res["gt"]]
        n_comp = count_components(find_mask(rec["image"], rec["source"], raw_cvc, raw_etis))
        tp, fp, fn = counts["TP"], sum(counts[t] for t in FP_TYPES), sum(counts[t] for t in FN_TYPES)
        per_image.append({"imagem": rec["image"], "fonte": rec["source"], "grupo": rec.get("group", ""),
                          "n_gt": len(res["gt"]), "n_pred": len(res["pred"]), "tp": tp, "fp": fp, "fn": fn,
                          "n_erros": fp + fn, **{t.lower(): counts[t] for t in ERROR_TYPES},
                          "area_rel_alvo_max": round(max(areas), 5) if areas else "",
                          "n_componentes": "" if n_comp is None else n_comp})
        for box, t, i in zip(res["pred"], res["pred_types"], res["pred_iou"]):
            detail.append({"imagem": rec["image"], "fonte": rec["source"], "tipo": t, "origem": "deteccao",
                           "conf": round(float(box[4]), 4), "iou_max": round(i, 4), "area_rel": "",
                           "tamanho_alvo": "", "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})
        for box, t, i, a in zip(res["gt"], res["gt_types"], res["gt_iou"], areas):
            detail.append({"imagem": rec["image"], "fonte": rec["source"], "tipo": t, "origem": "alvo",
                           "conf": "", "iou_max": round(i, 4), "area_rel": round(a, 5),
                           "tamanho_alvo": size_bin(a), "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})
            gt_rows.append({"fonte": rec["source"], "tamanho": size_bin(a), "tp": int(t == "TP"),
                            "fp": 0, "fn": int(t != "TP"), "n_gt": 1, "n_erros": int(t != "TP")})

    summary = summarize(per_image, "fonte", lambda r: r["fonte"])
    summary += summarize(per_image, "n_componentes", lambda r: (None if r["n_componentes"] == ""
                                                                else "1" if r["n_componentes"] == 1 else "2+"))
    summary += summarize(gt_rows, "tamanho_do_alvo", lambda r: r["tamanho"])
    for r in summary:
        if r["dimensao"] == "tamanho_do_alvo":
            # as linhas de tamanho contam alvos, não imagens, e só têm recall
            r["precisao"], r["fp"], r["imagens_com_erro"], r["frac_imagens_com_erro"] = "", "", "", ""
            r["n_imagens"] = ""

    ranked = sorted(per_image, key=lambda r: (-r["n_erros"], -r["n_gt"], r["imagem"]))
    total_errors = sum(r["n_erros"] for r in per_image)
    conc, running = [], 0
    for k, r in enumerate(ranked, 1):
        running += r["n_erros"]
        if k in (1, 3, 5, 10, 20, 30, 50) or k == len(ranked):
            conc.append({"k_imagens": k, "pct_das_imagens": round(100 * k / len(ranked), 1),
                         "erros_acumulados": running,
                         "pct_dos_erros": round(100 * running / total_errors, 1) if total_errors else 0.0})

    write_csv(out / "erros_por_imagem.csv", per_image)
    write_csv(out / "erros_detalhe.csv", detail)
    write_csv(out / "resumo_erros.csv", summary)
    write_csv(out / "concentracao.csv", conc)
    plot_error_types(out / "erros_por_fonte.png", per_image)
    (out / "config.json").write_text(json.dumps(
        {"dump": str(dump), "tag": tag, "split": args.split, "conf": conf, "iou": args.iou, "loc_iou": args.loc_iou,
         "tercis_area_rel": [float(q1), float(q2)], "componentes_disponiveis": bool(raw_cvc or raw_etis)},
        indent=2), encoding="utf-8")

    by_name = {r["image"]: (r, res) for r, res in zip(records, results)}
    drawn, missing = 0, 0
    for rank, r in enumerate((r for r in ranked if r["n_erros"] > 0), 1):
        if rank > args.top:
            break
        rec, res = by_name[r["imagem"]]
        if draw(data_dir / "images" / args.split / r["imagem"], rec, res,
                out / "top_erros" / f"{rank:02d}_{Path(r['imagem']).stem}.jpg"):
            drawn += 1
        else:
            missing += 1
    if missing:
        print(f"[aviso] {missing} imagem(ns) não encontradas em {data_dir / 'images' / args.split}; use --data-dir")

    tp = sum(r["tp"] for r in per_image)
    fp = sum(r["fp"] for r in per_image)
    fn = sum(r["fn"] for r in per_image)
    n_err_img = sum(1 for r in per_image if r["n_erros"])
    print(f"\n{len(per_image)} imagens: TP={tp} FP={fp} FN={fn}; {n_err_img} imagens com ao menos um erro")
    for t in ERROR_TYPES:
        print(f"  {t:15s} {sum(r[t.lower()] for r in per_image)}")
    print("\nConcentração dos erros nas piores imagens")
    for c in conc:
        print(f"  {c['k_imagens']:3d} imagens ({c['pct_das_imagens']:5.1f}%) -> {c['pct_dos_erros']:5.1f}% dos erros")
    print("\nPor fonte")
    for r in (r for r in summary if r["dimensao"] == "fonte"):
        print(f"  {r['categoria']:12s} n={r['n_imagens']:3d} TP={r['tp']:3d} FP={r['fp']:3d} FN={r['fn']:3d} "
              f"P={r['precisao']} R={r['recall']}")
    print(f"\nSaída em {out} ({drawn} imagens desenhadas)")


if __name__ == "__main__":
    main()