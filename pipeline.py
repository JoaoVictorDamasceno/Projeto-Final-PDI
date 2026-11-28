"""
Encadeia as etapas do projeto na ordem certa:

    1. dados          -> src/data_prep/consolidate_dataset.py
    2. validação      -> src/data_prep/validate_dataset.py
    3. treino         -> src/training/train_yolo.py
    4. quantização    -> src/optimization/quantize_tensorrt.py
    5. benchmark      -> src/evaluation/benchmark.py       (FPS lendo imagens do disco + métricas)
    6. benchmark_mem  -> src/evaluation/benchmark_mem.py   (FPS com imagens em memória, sem métricas)
    7. gráficos       -> src/evaluation/plot_results.py    (disco e memória)

Estratégias de caixas:

    sem flag     -> modo "projeto": --boxes components (1917 caixas)
    --baseline   -> modo "baseline": --boxes whole-mask (1879 caixas)

Tudo o que o modo produz fica em uma pasta própria, para um modo nunca
sobrescrever o outro:

    data/processed/<modo>/ (split random, padrão)
    data/processed/<modo>_grouped/ (split por sequência)
    results/checkpoints/<modo>/
    results/tables/<modo>/
    results/figures/<modo>/

Com --seed diferente de 42, o treino usa pastas próprias e os manifestos, tabelas
e gráficos ganham o sufixo _s<seed>; os resultados da semente 42 não são tocados.

Cada script também roda sozinho na sua pasta, isso aqui só encadeia com os
caminhos padrão do projeto. Use --skip pra pular etapa já feita (ex: já
treinou e só quer refazer o benchmark).

Este pipeline presume uma única máquina. Se o treino e a inferência ocorrem em
máquinas diferentes, rode as etapas separadamente (o engine TensorRT precisa ser
gerado na máquina do benchmark, e o manifesto guarda caminhos absolutos dos .pt).

A validação confere o dataset consolidado contra a contagem oficial do modo e
sai com código 1 se algo divergir, o que interrompe o pipeline antes do treino.

python pipeline.py \
    --hyperkvasir data/raw/HyperKvasir \
    --cvc-clinicdb data/raw/CVC-ClinicDB \
    --etis-larib data/raw/ETIS-LaribPolypDB \
    --device 0 [--baseline] [--seed 42]
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
SRC = ROOT / "src"
DATA_BASE = ROOT / "data" / "processed"
CKPT_BASE = ROOT / "results" / "checkpoints"
TABLES_BASE = ROOT / "results" / "tables"
FIGURES_BASE = ROOT / "results" / "figures"

STEPS = ["data", "validate", "train", "quantize", "benchmark", "benchmark_mem", "plot"]
DEFAULT_SEED = 42


def run(cmd):
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Pipeline completo do projeto")
    parser.add_argument("--hyperkvasir", required=True)
    parser.add_argument("--cvc-clinicdb", required=True)
    parser.add_argument("--etis-larib", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--models", nargs="+", help="ex: --models yolov8 yolov11 (padrão: todos)")
    parser.add_argument("--variants", nargs="+",
                        help="ex: --variants m (padrão: n m; xl não é treinado por limite de VRAM)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="semente do treino; != 42 gera manifestos, tabelas e gráficos com sufixo _s<seed>")
    parser.add_argument("--rounds", type=int, default=5,
                        help="rodadas de FPS por configuração nos benchmarks")
    parser.add_argument("--workspace", type=int, default=4,
                        help="GB de workspace do TensorRT na quantização")
    parser.add_argument("--split", choices=("random", "grouped"), default="random",
                        help="split dos dados; grouped mantém sequências de CVC/ETIS juntas")
    parser.add_argument("--baseline", action="store_true",
                        help="modo baseline: caixa única pela máscara inteira (CVC/ETIS) "
                             "e HyperKvasir sem filtro de contenção")
    parser.add_argument("--skip", nargs="*", default=[], choices=STEPS)
    args = parser.parse_args()
    py = sys.executable

    mode = "baseline" if args.baseline else "projeto"
    boxes = "whole-mask" if args.baseline else "components"
    experiment = mode if args.split == "random" else f"{mode}_{args.split}"
    sfx = "" if args.seed == DEFAULT_SEED else f"_s{args.seed}"
    data_dir = DATA_BASE / experiment
    ckpt_dir = CKPT_BASE / experiment
    tables_dir = TABLES_BASE / experiment
    figures_dir = FIGURES_BASE / experiment
    quant_manifest = ckpt_dir / f"quant_manifest{sfx}.json"
    table_disk = tables_dir / f"table1_results{sfx}.csv"
    table_mem = tables_dir / f"table1_mem{sfx}.csv"
    print(f"=== MODO: {mode} | boxes {boxes} | split {args.split} | seed {args.seed} ===")

    if "data" not in args.skip:
        cmd = [py, str(SRC / "data_prep" / "consolidate_dataset.py"),
               "--hyperkvasir", args.hyperkvasir,
               "--cvc-clinicdb", args.cvc_clinicdb,
               "--etis-larib", args.etis_larib,
               "--out", str(DATA_BASE),
               "--output-name", experiment,
               "--boxes", boxes,
               "--split", args.split]
        run(cmd)

    if "validate" not in args.skip:
        cmd = [py, str(SRC / "data_prep" / "validate_dataset.py"),
               "--data-dir", str(data_dir)]
        if args.split == "random":
            cmd.append("--reference")
        run(cmd)

    if "train" not in args.skip:
        train_cmd = [py, str(SRC / "training" / "train_yolo.py"),
                     "--data", str(data_dir / "data.yaml"),
                     "--project", str(ckpt_dir),
                     "--device", args.device,
                     "--imgsz", str(args.imgsz),
                     "--seed", str(args.seed)]
        if args.models:
            train_cmd += ["--models", *args.models]
        if args.variants:
            train_cmd += ["--variants", *args.variants]
        run(train_cmd)

    if "quantize" not in args.skip:
        run([py, str(SRC / "optimization" / "quantize_tensorrt.py"),
             "--manifest", str(ckpt_dir / f"training_manifest{sfx}.json"),
             "--imgsz", str(args.imgsz),
             "--device", args.device,
             "--workspace", str(args.workspace),
             "--out-manifest", str(quant_manifest)])

    if "benchmark" not in args.skip:
        run([py, str(SRC / "evaluation" / "benchmark.py"),
             "--quant-manifest", str(quant_manifest),
             "--data", str(data_dir / "data.yaml"),
             "--out", str(table_disk),
             "--imgsz", str(args.imgsz),
             "--rounds", str(args.rounds),
             "--device", args.device,
             "--test-images-dir", str(data_dir / "images" / "test")])

    if "benchmark_mem" not in args.skip:
        # só FPS: as métricas já saem do benchmark.py (model.val lê do disco nos dois)
        run([py, str(SRC / "evaluation" / "benchmark_mem.py"),
             "--quant-manifest", str(quant_manifest),
             "--data", str(data_dir / "data.yaml"),
             "--out", str(table_mem),
             "--imgsz", str(args.imgsz),
             "--rounds", str(args.rounds),
             "--device", args.device,
             "--test-images-dir", str(data_dir / "images" / "test"),
             "--skip-metrics"])

    if "plot" not in args.skip:
        for csv, plot_sfx in [(table_disk, ""), (table_mem, "_mem")]:
            if not csv.is_file():
                print(f"[aviso] {csv} não existe, gráfico correspondente não gerado")
                continue
            run([py, str(SRC / "evaluation" / "plot_results.py"),
                 "--csv", str(csv),
                 "--outdir", str(figures_dir),
                 "--suffix", f"{plot_sfx}{sfx}"])

    print(f"\npipeline ({experiment}, seed {args.seed}) concluído — resultados em:", ROOT / "results")


if __name__ == "__main__":
    main()
