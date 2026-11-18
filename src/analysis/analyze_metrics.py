"""
Análise offline das predições (nenhum modelo é executado): lê os dumps de predict_dump.py e
responde às causas candidatas do gap contra o artigo.

Para cada modelo (pasta de dump) e cada split, no total e por fonte (HyperKvasir, CVC, ETIS):

  1. resumo_map.csv         AP50 e AP50-95 recalculados (estilo Ultralytics), P e R no ponto de
                            melhor F1 (é o que box.mp / box.mr do Ultralytics medem) e se o AP50
                            fica acima de P e de R. O artigo reporta mAP quase sempre entre P e R.
  2. varredura_limiar.csv   para cada piso de confiança: TP, FP, FN, P, R, F1 (contagem com limiar
                            fixo, como o artigo descreve P e R) e o AP50 calculado só com as
                            detecções acima do piso. Mostra quanto o número muda só pelo método.
  3. bootstrap.csv          intervalo de 95% do AP50 por reamostragem:
                              imagem     sorteia imagens com reposição
                              grupo      sorteia grupos (sequência/bloco/pHash), a incerteza
                                         correta quando imagens vizinhas são correlacionadas
                              composicao sorteia quantas imagens vêm de cada fonte (multinomial,
                                         proporção do dataset inteiro) e reamostra dentro da
                                         fonte: variação de mAP só por composição do teste
  4. resumo_sementes.csv   média, desvio (n-1), mínimo e máximo do AP50 do teste por arquitetura, modo
                            de split e escopo, separando de onde vem a variação:
                              todas              todos os modelos da condição (mistura as duas fontes)
                              so_semente_treino  mesmo split, semente de treino diferente
                              so_semente_split   mesma semente de treino, split diferente
     comparacao_random_group.csv   diferença entre as médias de group e random, em desvios do random
  5. figuras                limiar_<tag>_<split>.png e map_por_split.png (AP50 do teste por modo de
                            split e por fonte, com --ref-map como linha de referência)
  6. notas_metodo.txt       definições usadas, para citar no relatório

O que isto NÃO faz: não mede ruído de treino nem o efeito do vazamento (isso exige retreinar),
e não prova a causa do gap; só diz o que cabe em cada explicação.

Uso:
    python src/analysis/analyze_metrics.py                       # todos os dumps em results/analise/predicoes
    python src/analysis/analyze_metrics.py --dumps results/analise/predicoes/baseline__yolov8_n_base \
        --splits test --bootstrap 2000 --ref-map 0.891
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

SCOPES = ("todas",) + common.SOURCES
DEFAULT_CONF_GRID = [0.001, 0.01, 0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
# composição do dataset inteiro (artigo, Seção 3.1), usada pelo bootstrap de composição
FULL_COMPOSITION = {"hyperkvasir": 1000, "cvcclinicdb": 612, "etislarib": 196}


def in_scope(items, scope):
    return items if scope == "todas" else [p for p in items if p.source == scope]


def bootstrap_ap50(items, kind: str, n_boot: int, rng: np.random.Generator) -> dict:
    n = len(items)
    confs = [p.conf for p in items]
    tps = [p.tp[:, 0] for p in items]
    n_gts = np.array([p.n_gt for p in items])
    observed = common.ap_at(*[np.concatenate(x) if x else np.zeros(0) for x in (confs, tps)], int(n_gts.sum()))

    groups: dict[str, list[int]] = {}
    by_source: dict[str, np.ndarray] = {}
    if kind == "grupo":
        for i, p in enumerate(items):
            groups.setdefault(p.group, []).append(i)
        group_keys = list(groups)
    if kind == "composicao":
        for s in common.SOURCES:
            idx = np.array([i for i, p in enumerate(items) if p.source == s])
            if idx.size:
                by_source[s] = idx
        probs = np.array([FULL_COMPOSITION[s] for s in by_source], dtype=float)
        probs /= probs.sum()
        source_keys = list(by_source)

    values = np.zeros(n_boot)
    for b in range(n_boot):
        if kind == "imagem":
            idx = rng.integers(0, n, n)
        elif kind == "grupo":
            pick = rng.integers(0, len(group_keys), len(group_keys))
            idx = np.concatenate([groups[group_keys[k]] for k in pick]).astype(int)
        else:
            counts = rng.multinomial(n, probs)
            idx = np.concatenate([rng.choice(by_source[s], c) for s, c in zip(source_keys, counts) if c > 0])
        conf = np.concatenate([confs[i] for i in idx])
        tp = np.concatenate([tps[i] for i in idx])
        values[b] = common.ap_at(conf, tp, int(n_gts[idx].sum()))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"observed": observed, "mean": float(values.mean()), "lo": float(lo), "hi": float(hi),
            "half_width": float((hi - lo) / 2), "n_units": len(groups) if kind == "grupo" else n}


def _stats(values: list[float]) -> dict:
    n = len(values)
    return {"n": n, "media": float(np.mean(values)), "desvio": float(np.std(values, ddof=1)) if n > 1 else "",
            "minimo": float(np.min(values)), "maximo": float(np.max(values))}


def seed_tables(summary: list[dict]) -> tuple[list[dict], list[dict]]:
    # Só o teste. Modelos sem semente de treino conhecida entram em "todas", não nas separadas.
    cond: dict[tuple, list[dict]] = {}
    for r in summary:
        if r["split"] == "test":
            cond.setdefault((r["arch"], r["split_mode"], r["escopo"]), []).append(r)

    rows = []
    for (arch, mode, scope), rs in sorted(cond.items()):
        head = {"arquitetura": arch, "split_mode": mode, "escopo": scope}
        rows.append({**head, "tipo_variacao": "todas", "fixo": "",
                     **_stats([r["ap50"] for r in rs])})
        known = [r for r in rs if r["train_seed"] is not None]
        for key, label, other in (("split_seed", "so_semente_treino", "train_seed"),
                                  ("train_seed", "so_semente_split", "split_seed")):
            fixed: dict = {}
            for r in known:
                fixed.setdefault(r[key], []).append(r)
            for value, group in sorted(fixed.items(), key=lambda kv: str(kv[0])):
                if len({r[other] for r in group}) >= 2:
                    rows.append({**head, "tipo_variacao": label, "fixo": f"{key}={value}",
                                 **_stats([r["ap50"] for r in group])})

    comp = []
    for (arch, mode, scope), rs in sorted(cond.items()):
        if mode != "random" or (arch, "group", scope) not in cond:
            continue
        rnd, grp = _stats([r["ap50"] for r in rs]), _stats([r["ap50"] for r in cond[(arch, "group", scope)]])
        diff = grp["media"] - rnd["media"]
        ratio = abs(diff) / rnd["desvio"] if rnd["desvio"] not in ("", 0.0) else ""
        warn = []
        if rnd["n"] < 3:
            warn.append(f"só {rnd['n']} modelo(s) random")
        if grp["n"] < 2:
            warn.append(f"só {grp['n']} modelo(s) group")
        comp.append({"arquitetura": arch, "escopo": scope, "n_random": rnd["n"], "media_random": rnd["media"],
                     "desvio_random": rnd["desvio"], "n_group": grp["n"], "media_group": grp["media"],
                     "desvio_group": grp["desvio"], "diferenca_group_menos_random": diff,
                     "diferenca_em_desvios_do_random": ratio, "aviso": "; ".join(warn)})
    return rows, comp


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_sweep(path: Path, sweep_rows: list[dict], title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in sweep_rows if r["escopo"] == "todas"]
    x = [r["conf_min"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for key, label in (("ap50", "AP50 (só com detecções acima do piso)"), ("p", "Precisão"),
                       ("r", "Recall"), ("f1", "F1")):
        ax.plot(x, [r[key] for r in rows], marker="o", label=label)
    ax.set_xlabel("piso de confiança")
    ax.set_ylabel("valor")
    ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_by_split(path: Path, summary: list[dict], ref_map: float | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in summary if r["split"] == "test"]
    if not rows:
        return
    labels = sorted({f"{r['split_mode']} s{r['split_seed']}" for r in rows})
    fig, axes = plt.subplots(1, len(SCOPES), figsize=(3.6 * len(SCOPES), 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, scope in zip(axes, SCOPES):
        for r in (r for r in rows if r["escopo"] == scope):
            xi = labels.index(f"{r['split_mode']} s{r['split_seed']}")
            ax.scatter(xi + rng.uniform(-0.12, 0.12), r["ap50"], s=28)
        if ref_map is not None:
            ax.axhline(ref_map, color="k", ls="--", lw=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(scope, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("AP50 no teste")
    if ref_map is not None:
        axes[-1].text(0.98, ref_map, f" ref. {ref_map:.3f}", transform=axes[-1].get_yaxis_transform(),
                      ha="right", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


NOTES = """Métodos usados em analyze_metrics.py

AP: replica o Ultralytics 8.4.215 (selftest_metrics.py compara com o código real do pacote).
  Detecções em ordem decrescente de confiança; cada uma toma o alvo livre de maior IoU em cada
  limiar de IoU; AP com interpolação de 101 pontos; AP50 = limiar de IoU 0,50; AP50-95 = média
  dos 10 limiares 0,50:0,05:0,95. Versões antigas do Ultralytics pareiam de outro modo.
P e R "melhor F1": ponto de máximo da curva F1 suavizada, como o box.mp e o box.mr do
  Ultralytics. Não é um limiar fixo.
Varredura de limiar: para cada piso, as detecções abaixo dele são descartadas ANTES do pareamento;
  TP/FP/FN contam com IoU >= 0,5; P = TP/(TP+FP); R = TP/(TP+FN). O AP50 da varredura usa só as
  detecções acima do piso. O artigo não informa o limiar usado.
Bootstrap: 95% por percentis da distribuição reamostrada. "grupo" usa a coluna grupo do manifesto
  do split (n/d = a imagem é o próprio grupo). No ETIS o grupo é um proxy numérico (bloco de ids).
  "composicao" sorteia a contagem por fonte (multinomial com a proporção do dataset inteiro,
  1000/612/196) e reamostra imagens dentro da fonte.
Limites: um valor por modelo e por split não mede ruído de treino; só retreinar com outras
  sementes mede isso. Nada aqui identifica a causa do gap; só mostra o que cabe em cada hipótese.
"""


def main():
    parser = argparse.ArgumentParser(description="Análise offline das predições")
    parser.add_argument("--dump-root", default="results/analise/predicoes")
    parser.add_argument("--dumps", nargs="+", default=None,
                        help="pastas de dump específicas (padrão: todas em --dump-root)")
    parser.add_argument("--out", default="results/analise/metricas")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--conf-grid", nargs="+", type=float, default=DEFAULT_CONF_GRID)
    parser.add_argument("--bootstrap", type=int, default=2000, help="reamostragens; 0 desliga")
    parser.add_argument("--bootstrap-splits", nargs="+", default=["test"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ref-map", type=float, default=None,
                        help="valor de referência (ex.: mAP do artigo) para a linha da figura")
    args = parser.parse_args()

    dumps = [Path(d) for d in args.dumps] if args.dumps else common.list_dumps(Path(args.dump_root))
    if not dumps:
        raise SystemExit(f"nenhum dump encontrado em {args.dump_root} (rode predict_dump.py)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    summary, sweep, boot = [], [], []
    for dump in dumps:
        meta = common.read_meta(dump)
        tag = meta.get("tag", dump.name)
        for split in args.splits:
            if split not in common.available_splits(dump):
                continue
            records = common.load_dump(dump, split)
            base = {"tag": tag, "arquitetura_run": meta.get("arch") or tag,
                    "split_mode": meta.get("split_mode", "random"),
                    "split_seed": meta.get("split_seed", 42), "train_seed": meta.get("train_seed"),
                    "split": split}
            prep = common.prepare(records)

            for scope in SCOPES:
                items = in_scope(prep, scope)
                if not items:
                    continue
                res = common.evaluate_items(items)
                summary.append({**base, "escopo": scope, "n_imagens": res["n_images"], "n_gt": res["n_gt"],
                                "ap50": res["ap50"], "ap50_95": res["ap50_95"], "p_melhor_f1": res["p"],
                                "r_melhor_f1": res["r"], "conf_melhor_f1": res["conf_best_f1"],
                                "ap50_acima_de_p_e_r": res["ap50"] > max(res["p"], res["r"])})

            for c in args.conf_grid:
                prep_c = common.prepare(records, conf_min=c, thresholds=np.array([0.5]))
                for scope in SCOPES:
                    items = in_scope(prep_c, scope)
                    if not items:
                        continue
                    tp = sum(int(p.tp[:, 0].sum()) for p in items)
                    n_pred = sum(len(p.conf) for p in items)
                    n_gt = sum(p.n_gt for p in items)
                    fp, fn = n_pred - tp, n_gt - tp
                    p_ = tp / (tp + fp) if tp + fp else 0.0
                    r_ = tp / n_gt if n_gt else 0.0
                    sweep.append({**base, "escopo": scope, "conf_min": c, "tp": tp, "fp": fp, "fn": fn,
                                  "p": p_, "r": r_, "f1": 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0,
                                  "ap50": common.evaluate_items(items)["ap50"]})

            this_sweep = [r for r in sweep if r["tag"] == tag and r["split"] == split]
            plot_sweep(out / f"limiar_{tag}_{split}.png", this_sweep, f"{tag} — {split}")

            if args.bootstrap and split in args.bootstrap_splits:
                for scope in SCOPES:
                    items = in_scope(prep, scope)
                    if len(items) < 2:
                        continue
                    kinds = ("imagem", "grupo", "composicao") if scope == "todas" else ("imagem",)
                    for kind in kinds:
                        b = bootstrap_ap50(items, kind, args.bootstrap, rng)
                        boot.append({**base, "escopo": scope, "tipo": kind, "n_boot": args.bootstrap,
                                     "n_unidades": b["n_units"], "ap50_observado": b["observed"],
                                     "ap50_media_boot": b["mean"], "ic95_inf": b["lo"], "ic95_sup": b["hi"],
                                     "meia_largura": b["half_width"]})

    for r in summary:
        r["arch"] = r["arquitetura_run"]
    seeds, comparison = seed_tables(summary)
    write_csv(out / "resumo_sementes.csv", seeds)
    write_csv(out / "comparacao_random_group.csv", comparison)
    write_csv(out / "resumo_map.csv", summary)
    write_csv(out / "varredura_limiar.csv", sweep)
    write_csv(out / "bootstrap.csv", boot)
    plot_by_split(out / "map_por_split.png", summary, args.ref_map)
    (out / "notas_metodo.txt").write_text(NOTES, encoding="utf-8")

    print(f"\n{'modelo':44s} {'split':5s} {'AP50':>6s} {'AP50-95':>8s} {'P':>6s} {'R':>6s}  AP50>P,R")
    for r in (r for r in summary if r["escopo"] == "todas"):
        print(f"{r['tag'][:44]:44s} {r['split']:5s} {r['ap50']:6.3f} {r['ap50_95']:8.3f} "
              f"{r['p_melhor_f1']:6.3f} {r['r_melhor_f1']:6.3f}  {'sim' if r['ap50_acima_de_p_e_r'] else 'não'}")
    print("\nAP50 por fonte (teste)")
    for r in (r for r in summary if r["split"] == "test" and r["escopo"] != "todas"):
        print(f"  {r['tag'][:40]:40s} {r['escopo']:12s} n={r['n_imagens']:3d} AP50={r['ap50']:.3f}")
    if seeds:
        print("\nAP50 no teste por condição (todas as fontes)")
        for r in (r for r in seeds if r["escopo"] == "todas"):
            sd = f"{r['desvio']:.4f}" if r["desvio"] != "" else "  n/a "
            print(f"  {r['arquitetura']:12s} {r['split_mode']:7s} {r['tipo_variacao']:18s} {r['fixo']:14s} "
                  f"n={r['n']} média={r['media']:.4f} desvio={sd} [{r['minimo']:.4f}, {r['maximo']:.4f}]")
        for c in (c for c in comparison if c["escopo"] == "todas"):
            ratio = (f"{c['diferenca_em_desvios_do_random']:.1f} desvios do random"
                     if c["diferenca_em_desvios_do_random"] != "" else "sem desvio para comparar")
            print(f"  {c['arquitetura']}: group − random = {c['diferenca_group_menos_random']:+.4f} ({ratio})"
                  + (f"  [AVISO: {c['aviso']}]" if c["aviso"] else ""))
        print("  Com poucas sementes o desvio é pouco confiável; leia como ordem de grandeza.")
    if boot:
        print("\nIC95% do AP50 no teste (todas as fontes)")
        for r in (r for r in boot if r["escopo"] == "todas"):
            print(f"  {r['tag'][:40]:40s} {r['tipo']:10s} {r['ap50_observado']:.3f}  "
                  f"[{r['ic95_inf']:.3f}, {r['ic95_sup']:.3f}]  ±{r['meia_largura']:.3f}")
    print(f"\nArquivos em {out}")


if __name__ == "__main__":
    main()