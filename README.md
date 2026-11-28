# Detecção de pólipos em tempo real com YOLO

Reprodução e análise da metodologia do artigo *Otimização de Modelos de Visão
Computacional via Quantização para Detecção de Pólipos em Tempo Real* (Teixeira
et al.; referência em [`docs/references.md`](docs/references.md)). O projeto
treina variantes YOLO, exporta versões FP16 com TensorRT e compara desempenho e
métricas de detecção.

## Começar

Crie um ambiente Python, instale as dependências e obtenha os datasets
HyperKvasir, CVC-ClinicDB e ETIS-Larib. Os datasets não são distribuídos neste
repositório.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Depois de colocar os datasets nos caminhos abaixo, execute o pipeline:

```bash
python pipeline.py \
    --hyperkvasir data/raw/HyperKvasir \
    --cvc-clinicdb data/raw/CVC-ClinicDB \
    --etis-larib data/raw/ETIS-LaribPolypDB \
    --device 0
```

Por padrão, o pipeline gera as caixas `components` e usa o split aleatório. A
flag `--baseline` seleciona `whole-mask`; `--split grouped` mantém sequências de
CVC e ETIS juntas. Os dados, checkpoints, tabelas e figuras ficam em pastas
separadas por modo e split. Para executar apenas a preparação ou consultar os
comandos de validação e auditoria, veja o [guia de preparação](docs/data_preparation.md).

TensorRT precisa ser instalado separadamente, de acordo com a GPU, o driver e o
ambiente CUDA da máquina de inferência.

## Estrutura

```text
data/raw/                 datasets originais (não incluídos)
data/processed/           datasets consolidados por modo e split
src/data_prep/             scripts de preparação, validação e auditoria
  core/                    coleta, caixas/YOLO, splits e escrita
  groups.json              grupos de sequências para --split grouped
  reference.json           contagens usadas por --reference
src/training/              fine-tuning dos modelos
src/optimization/          exportação TensorRT FP16
src/evaluation/            benchmarks e gráficos
results/                   checkpoints, tabelas, figuras e auditorias
docs/                      guias, decisões e referências
pipeline.py                execução sequencial das etapas
```

## Guias

- [Preparação e auditoria dos dados](docs/data_preparation.md): estratégias de
  caixas, divisões, validação e inspeção das fontes.
- [Execução](docs/usage.md): pipeline, treino, quantização, benchmarks e gráficos.
- [Metodologia e escopo](docs/methodology.md): estratégias `whole-mask` e
  `components`, protocolo experimental e diferenças em relação ao artigo.
- [Registro de decisões](docs/decisions_log.md): investigações e evidências que
  motivaram escolhas do projeto.
- [Referências](docs/references.md): artigo base, datasets e parâmetros adotados.

As dependências estão listadas em `requirements.txt`; os parâmetros de
referência adotados estão em [`docs/references.md`](docs/references.md).
