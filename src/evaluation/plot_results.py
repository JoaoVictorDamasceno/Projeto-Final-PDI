"""
plot_results.py

Gera dois gráficos a partir do CSV produzido pelo benchmark.py ou benchmark_mem.py:
  - comparação de FPS (base FP32 vs FP16) por variante/arquitetura
  - trade-off mAP@0.5 x FPS pras configurações FP16
Os dois trazem o nome de cada YOLO (YOLOv8, YOLOv9, YOLOv11) nas representações.
Se o CSV tiver a coluna FPS_desvio, o desvio entre rodadas aparece como barra de erro.

Para gerar os gráficos de disco e de memória na mesma pasta sem sobrescrever,
use --suffix (ex.: --suffix _mem).

python src/evaluation/plot_results.py --csv results/tables/table1_results.csv --outdir results/figures
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sem tela (container)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

VARIANT_ORDER = ["Nano (n)", "Medium (m)"]
MODEL_ORDER = ["YOLOv8", "YOLOv9", "YOLOv11"]
FPS_THRESHOLD = 60


def plot_fps_comparison(df: pd.DataFrame, outpath: Path):
    variants = [v for v in VARIANT_ORDER if (df["Variante"] == v).any()]
    if not variants:
        raise SystemExit("nenhuma variante conhecida encontrada no CSV")
    has_std = "FPS_desvio" in df.columns

    fig, axes = plt.subplots(len(variants), 1, figsize=(8, 3.6 * len(variants) + 1),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]

    for ax, variant in zip(axes, variants):
        sub = df[df["Variante"] == variant]
        x = range(len(MODEL_ORDER))
        width = 0.35

        base_vals, fp16_vals, base_err, fp16_err, gains = [], [], [], [], []
        for model in MODEL_ORDER:
            row_base = sub[(sub["Modelo"] == model) & (sub["Quantizacao"] == "Base (FP32)")]
            row_fp16 = sub[(sub["Modelo"] == model) & (sub["Quantizacao"] == "FP16")]
            b = row_base["FPS"].values[0] if len(row_base) else 0
            f = row_fp16["FPS"].values[0] if len(row_fp16) else 0
            base_vals.append(b)
            fp16_vals.append(f)
            base_err.append(row_base["FPS_desvio"].fillna(0).values[0] if has_std and len(row_base) else 0)
            fp16_err.append(row_fp16["FPS_desvio"].fillna(0).values[0] if has_std and len(row_fp16) else 0)
            gains.append(((f - b) / b * 100) if b else 0)

        bar_kw = dict(capsize=3, error_kw={"elinewidth": 0.8})
        ax.bar([i - width / 2 for i in x], base_vals, width, yerr=base_err if has_std else None,
               label="Base FP32 (PyTorch)", color="white", edgecolor="black", **bar_kw)
        ax.bar([i + width / 2 for i in x], fp16_vals, width, yerr=fp16_err if has_std else None,
               label="FP16 (TensorRT)", color="gray", edgecolor="black", hatch="//", **bar_kw)

        for i, (b, f, g, be, fe) in enumerate(zip(base_vals, fp16_vals, gains, base_err, fp16_err)):
            ax.text(i - width / 2, b + be + 1, f"{b:.1f}", ha="center", fontsize=8)
            ax.text(i + width / 2, f + fe + 1, f"{f:.1f} ({g:+.1f}%)", ha="center", fontsize=8)

        ax.axhline(FPS_THRESHOLD, color="red", linestyle="--", linewidth=0.8)
        ax.set_ylabel("FPS")
        ax.set_title(variant, loc="right", fontsize=9)
        ax.set_xticks(list(x))
        ax.set_xticklabels(MODEL_ORDER, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", labelbottom=True)
        tops = [v + e for v, e in zip(base_vals + fp16_vals, base_err + fp16_err)]
        ax.set_ylim(0, max(tops + [FPS_THRESHOLD]) * 1.25)

    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("FPS por arquitetura/variante — base FP32 vs FP16")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"gráfico de FPS salvo em: {outpath}")


def plot_tradeoff(df: pd.DataFrame, outpath: Path):
    fp16_df = df[df["Quantizacao"] == "FP16"].dropna(subset=["FPS", "mAP@0.5"])
    if fp16_df.empty:
        print("[aviso] sem mAP@0.5 no CSV (ex.: --skip-metrics); gráfico de trade-off não gerado")
        return
    has_std = "FPS_desvio" in fp16_df.columns

    markers = {"YOLOv8": "o", "YOLOv9": "s", "YOLOv11": "D"}
    facecolors = {"Nano (n)": "white", "Medium (m)": "gray"}

    fig, ax = plt.subplots(figsize=(7, 6))
    for _, row in fp16_df.iterrows():
        if has_std:
            ax.errorbar(row["FPS"], row["mAP@0.5"], xerr=0 if pd.isna(row["FPS_desvio"]) else row["FPS_desvio"],
                        fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
        ax.scatter(
            row["FPS"], row["mAP@0.5"],
            marker=markers.get(row["Modelo"], "o"),
            s=90,
            facecolors=facecolors.get(row["Variante"], "gray"),
            edgecolors="black",
            linewidths=1.2,
            zorder=3,
        )
        ax.annotate(row["Modelo"], (row["FPS"], row["mAP@0.5"]),
                    textcoords="offset points", xytext=(8, 6), fontsize=9, fontweight="bold")

    handles = [Line2D([0], [0], marker=markers[m], linestyle="", markerfacecolor="white",
                      markeredgecolor="black", markersize=9, label=m)
               for m in MODEL_ORDER if (fp16_df["Modelo"] == m).any()]
    handles.append(Line2D([0], [0], color="red", linestyle="--", linewidth=0.8, label="limiar 60 FPS"))
    ax.axvline(FPS_THRESHOLD, color="red", linestyle="--", linewidth=0.8)

    ax.set_xlabel("FPS")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("mAP@0.5 x FPS — variantes FP16")
    ax.margins(x=0.15, y=0.15)
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"gráfico de trade-off salvo em: {outpath}")


def main():
    parser = argparse.ArgumentParser(description="Gráficos comparativos dos resultados")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--suffix", default="", help="acrescentado ao nome dos arquivos de saída")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    plot_fps_comparison(df, outdir / f"fps_comparacao{args.suffix}.png")
    plot_tradeoff(df, outdir / f"tradeoff_map_fps{args.suffix}.png")


if __name__ == "__main__":
    main()