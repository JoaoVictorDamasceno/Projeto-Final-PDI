# Execução

## Pipeline completo

O pipeline atual chama o consolidador com `--boxes` e `--split`, valida pelo
`manifest.json` e encadeia treino, quantização, benchmarks e gráficos. O comando
abaixo preserva o modo padrão histórico `projeto` (estratégia `components`) e
usa split aleatório:

```bash
python pipeline.py \
    --hyperkvasir data/raw/HyperKvasir \
    --cvc-clinicdb data/raw/CVC-ClinicDB \
    --etis-larib data/raw/ETIS-LaribPolypDB \
    --device 0
```

Use `--baseline` para selecionar `whole-mask`, ou `--split grouped` para manter
sequências de CVC e ETIS no mesmo split. No split aleatório, os dados ficam em
`data/processed/projeto` ou `data/processed/baseline`, mantendo os caminhos
anteriores. Para o split agrupado, os diretórios recebem o sufixo `_grouped`.
Checkpoints, tabelas e figuras seguem a mesma separação. `--skip` pula etapas
já concluídas; as etapas aceitas são `data`, `validate`, `train`, `quantize`,
`benchmark`, `benchmark_mem` e `plot`.

O pipeline só executa todas as etapas quando os pesos, as dependências de
treino/avaliação, TensorRT e uma GPU compatível estão disponíveis. Para rodar
apenas a preparação e validação, ou consultar o modo externo e as auditorias,
veja o [guia de preparação](data_preparation.md).

## Treino

```bash
python src/training/train_yolo.py \
    --data data/processed/<boxes>_<split>/data.yaml \
    --project results/checkpoints/<experimento> \
    --variants n m [--seed 42] [--imgsz 640]
```

O manifesto é atualizado após cada modelo bem-sucedido e mesclado com as
entradas existentes. Uma falha não impede as demais tentativas; o script termina
com código 1 se algum treino falhar. O ambiente e os hiperparâmetros ficam
registrados ao lado do manifesto. Com seed diferente de 42, manifesto e nomes
de execução recebem o sufixo `_s<seed>`.

## Quantização TensorRT

Instale TensorRT compatível com a máquina de inferência e exporte os pesos nessa
mesma máquina:

```bash
python src/optimization/quantize_tensorrt.py \
    --manifest results/checkpoints/<experimento>/training_manifest.json \
    --out-manifest results/checkpoints/<experimento>/quant_manifest.json \
    --workspace 4
```

O manifesto registra os arquivos `.pt` e `.engine`, o tamanho de imagem, o
workspace e as versões de software/GPU. O engine depende da GPU e da versão do
TensorRT em que foi criado. Se treino e inferência ocorrerem em máquinas
diferentes, copie os pesos e execute exportação e benchmarks na máquina de
inferência.

## Benchmarks

Os benchmarks compartilham o protocolo de medição e diferem no que é fornecido
ao `predict`: `benchmark.py` passa caminhos de arquivos, incluindo leitura e
decodificação no tempo; `benchmark_mem.py` carrega as imagens antes da medição,
para medir sem I/O de disco. Os resultados e pesos devem corresponder ao mesmo
experimento e ao `data.yaml` da estratégia/split usados para treiná-los.

Cada rodada percorre todas as imagens; há 10 chamadas iniciais e uma passada
completa de aquecimento, depois cinco rodadas medidas por padrão. A GPU é
sincronizada após cada predição. Os resultados incluem FPS por rodada,
média/desvio, latência média/p95 e uma leitura pontual de clock, temperatura e
potência. Variação acima de 5% entre rodadas gera um aviso no log. O benchmark em
disco também calcula precisão, recall e mAP@0.5; no benchmark em memória essas
métricas são opcionais (`--skip-metrics`), pois `model.val()` lê os dados do
disco em ambos.

Exemplos de execução independente:

```bash
python src/evaluation/benchmark.py \
    --quant-manifest results/checkpoints/<experimento>/quant_manifest.json \
    --data data/processed/<boxes>_<split>/data.yaml \
    --out results/tables/<experimento>/table1_results.csv \
    --test-images-dir data/processed/<boxes>_<split>/images/test --rounds 5

python src/evaluation/benchmark_mem.py \
    --quant-manifest results/checkpoints/<experimento>/quant_manifest.json \
    --data data/processed/<boxes>_<split>/data.yaml \
    --out results/tables/<experimento>/table1_mem.csv \
    --test-images-dir data/processed/<boxes>_<split>/images/test \
    --skip-metrics --rounds 5
```

Para gerar gráficos de uma tabela:

```bash
python src/evaluation/plot_results.py \
    --csv results/tables/<experimento>/table1_mem.csv \
    --outdir results/figures/<experimento> --suffix _mem
```

O gráfico de trade-off mAP/FPS exige colunas de mAP no CSV.

## Arquivos e máquina de execução

Com seed de treino diferente de 42, tabelas e gráficos recebem `_s<seed>`. O
projeto presume uma única máquina; engines TensorRT não são portáveis entre GPUs
e versões do runtime. Os caminhos do manifesto de treino são absolutos, então
ajuste-os se mover os pesos para outra máquina.
