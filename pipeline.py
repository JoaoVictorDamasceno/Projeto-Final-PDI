"""
Encadeia as etapas do projeto na ordem certa:

    1. dados          -> src/data_prep/consolidate_dataset.py
    2. validação      -> src/data_prep/validate_dataset.py
    3. treino         -> src/training/train_yolo.py
    4. quantização    -> src/optimization/quantize_tensorrt.py
    5. benchmark      -> src/evaluation/benchmark.py       (FPS lendo imagens do disco + métricas)
    6. benchmark_mem  -> src/evaluation/benchmark_mem.py   (FPS com imagens em memória, sem métricas)
    7. gráficos       -> src/evaluation/plot_results.py    (disco e memória)

Modos (uma única flag):

    sem flag     -> modo "projeto": caixas por contorno + filtros (1917 caixas)
    --baseline   -> modo "baseline": nossa interpretação do artigo, sem filtros (1879 caixas)

Split (flags independentes da semente de treino):

    --split-mode random   (padrão) por imagem; com --split-seed 42 é o split de sempre
    --split-mode group    por grupo (sequência no CVC, bloco de ids no ETIS, pHash no
                          HyperKvasir); descarta o buffer do ETIS, então o total fica < 1808
    --split-seed N        semente do split (padrão 42)

Tudo o que o modo produz fica em uma pasta própria, para um modo nunca
sobrescrever o outro. <pasta> = <modo> se random e seed 42; senão
<modo>_<random|group>_s<split-seed> (mesma regra do consolidate_dataset.py):

    data/processed/<pasta>/
    results/checkpoints/<pasta>/
    results/tables/<pasta>/
    results/figures/<pasta>/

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
    --device 0 [--baseline] [--seed 42] [--split-mode random|group] [--split-seed 42]
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
SRC = ROOT / "src"
DATA_BASE = ROOT / "data" / "processed"        # o consolidate acrescenta <modo> a este caminho
CKPT_BASE = ROOT / "results" / "checkpoints"
TABLES_BASE = ROOT / "results" / "tables"
FIGURES_BASE = ROOT / "results" / "figures"

STEPS = ["data", "validate", "train", "quantize", "benchmark", "benchmark_mem", "plot"]
DEFAULT_SEED = 42
DEFAULT_SPLIT_SEED = 42


def folder_name(mode, split_mode, split_seed):
    # mesma regra de output_folder_name() em consolidate_dataset.py
    if split_mode == "random" and split_seed == DEFAULT_SPLIT_SEED:
        return mode
    return f"{mode}_{split_mode}_s{split_seed}"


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
    parser.add_argument("--baseline", action="store_true",
                        help="modo baseline: caixa única pela máscara inteira (CVC/ETIS) "
                             "e HyperKvasir sem filtro de contenção")
    parser.add_argument("--split-mode", choices=("random", "group"), default="random",
                        help="random: por imagem (padrão); group: por grupo, sem frames "
                             "quase idênticos entre treino e teste")
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED,
                        help="semente do split, separada da semente de treino (--seed)")
    parser.add_argument("--skip", nargs="*", default=[], choices=STEPS)
    args = parser.parse_args()
    py = sys.executable

    mode = "baseline" if args.baseline else "projeto"
    sfx = "" if args.seed == DEFAULT_SEED else f"_s{args.seed}"
    folder = folder_name(mode, args.split_mode, args.split_seed)
    data_dir = DATA_BASE / folder
    ckpt_dir = CKPT_BASE / folder
    tables_dir = TABLES_BASE / folder
    figures_dir = FIGURES_BASE / folder
    quant_manifest = ckpt_dir / f"quant_manifest{sfx}.json"
    table_disk = tables_dir / f"table1_results{sfx}.csv"
    table_mem = tables_dir / f"table1_mem{sfx}.csv"
    print(f"=== MODO: {mode} | split {args.split_mode} (seed {args.split_seed}) "
          f"| pasta: {folder} | seed de treino {args.seed} ===")

    if "data" not in args.skip:
        cmd = [py, str(SRC / "data_prep" / "consolidate_dataset.py"),
               "--hyperkvasir", args.hyperkvasir,
               "--cvc-clinicdb", args.cvc_clinicdb,
               "--etis-larib", args.etis_larib,
               "--out", str(DATA_BASE),  # o consolidate grava em <out>/<pasta>
               "--split-mode", args.split_mode,
               "--split-seed", str(args.split_seed)]
        if args.baseline:
            cmd.append("--baseline")
        run(cmd)

    if "validate" not in args.skip:
        cmd = [py, str(SRC / "data_prep" / "validate_dataset.py"),
               "--data-dir", str(data_dir),
               "--cvc-metadata", str(Path(args.cvc_clinicdb) / "metadata.csv")]
        if args.baseline:
            cmd.append("--baseline")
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

    print(f"\npipeline ({folder}, seed de treino {args.seed}) concluído — resultados em:", ROOT / "results")


if __name__ == "__main__":
    main()