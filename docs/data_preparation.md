# Preparação e auditoria dos dados

## Estrutura esperada

Os datasets originais não são distribuídos neste repositório. Informe suas
pastas ao script ou coloque-os nos caminhos convencionados:

```text
HyperKvasir/                 images/ e bounding-boxes.json
CVC-ClinicDB/                PNG/Original/ e PNG/Ground Truth/
ETIS-LaribPolypDB/           images/ e masks/
```

## Consolidar e validar

O consolidado recebe duas escolhas independentes: `--boxes` define como obter
as caixas e `--split` define como separar as amostras. A saída fica em
`<out>/<boxes>_<split>`.

O exemplo abaixo gera a interpretação baseline das caixas com divisão aleatória
por imagem:

```bash
python src/data_prep/consolidate_dataset.py \
    --hyperkvasir data/raw/HyperKvasir \
    --cvc-clinicdb data/raw/CVC-ClinicDB \
    --etis-larib data/raw/ETIS-LaribPolypDB \
    --out data/processed \
    --boxes whole-mask \
    --split random

python src/data_prep/validate_dataset.py \
    --data-dir data/processed/whole-mask_random \
    --reference
```

Para usar caixas por componente, troque `whole-mask` por `components`; para
dividir sequências inteiras, troque `random` por `grouped`:

```bash
python src/data_prep/consolidate_dataset.py \
    --hyperkvasir data/raw/HyperKvasir \
    --cvc-clinicdb data/raw/CVC-ClinicDB \
    --etis-larib data/raw/ETIS-LaribPolypDB \
    --out data/processed \
    --boxes components \
    --split grouped

python src/data_prep/validate_dataset.py \
    --data-dir data/processed/components_grouped
```

O argumento opcional `--groups-file` permite informar outro arquivo de grupos;
por padrão, o script usa `src/data_prep/groups.json`. `random` divide imagens
com seed 42. `grouped` mantém cada sequência do CVC e do ETIS no mesmo split,
distribuindo grupos separadamente por fonte; cada imagem do HyperKvasir forma
seu próprio grupo. Os tamanhos dos splits agrupados podem variar conforme os
grupos definidos.

Por padrão, a pasta de saída usa `<boxes>_<split>`. O argumento opcional
`--output-name` permite escolher o nome da subpasta; o pipeline usa essa opção
para preservar `data/processed/projeto` e `data/processed/baseline` no split
aleatório histórico.

`validate_dataset.py` confere o manifesto, contagens, labels, formato YOLO,
legibilidade das imagens e, quando há grupos, se algum grupo atravessa splits.
Use `--reference` para comparar as contagens de reprodução do artigo; essa
opção vale somente para os três datasets internos com `--split random`.

Para o split aleatório, a referência contém 1808 imagens, divididas em
1446/181/181. As contagens de caixas são:

| Estratégia | Total | HyperKvasir | CVC-ClinicDB | ETIS-Larib |
| --- | ---: | ---: | ---: | ---: |
| `whole-mask` | 1879 | 1071 | 612 | 196 |
| `components` | 1917 | 1063 | 646 | 208 |

`whole-mask` é a interpretação baseline do artigo: CVC e ETIS recebem uma caixa
pelos extremos de toda a máscara, e as caixas do JSON do HyperKvasir não passam
pelo filtro de contenção. `components` cria uma caixa por contorno externo,
descarta contornos com área menor que 2 px² e remove do HyperKvasir caixas
totalmente contidas em outra. A interpretação e as limitações estão em
[Metodologia e escopo](methodology.md).

Cada execução recria `images/` e `labels/` dentro da pasta de saída escolhida e
grava `data.yaml` e `manifest.json`.

## Dataset externo somente para teste

O script `external_dataset.py` prepara, por exemplo, o BKAI Neopolyp em uma
pasta de teste, sem divisão treino/validação:

```bash
python src/data_prep/external_dataset.py \
    --source bkai \
    --root /caminho/para/bkai-igh-neopolyp \
    --out data/external \
    --boxes whole-mask \
    --limit 181
```

`--limit` seleciona uma amostra aleatória reproduzível; `--seed` altera a
semente, e `--keep-empty` mantém imagens sem caixa com label vazio. A saída é
`<out>/<source>_<boxes>`. O validador confere o manifesto; `--reference` não se
aplica ao dataset externo.

## Ferramentas de auditoria

Inventarie o número bruto de caixas por imagem e salve exemplos visuais dos
casos com várias caixas:

```bash
python src/data_prep/scan_multibox_sources.py \
    --hyperkvasir-dir data/raw/HyperKvasir \
    --cvc-dir data/raw/CVC-ClinicDB \
    --etis-dir data/raw/ETIS-LaribPolypDB \
    --out-logs-dir results/audit \
    --samples-dir data/samples/inventario_bruto
```

`verify_mask_filter.py` revisa o filtro de área aplicado à estratégia
`components` em CVC e ETIS:

```bash
python src/data_prep/verify_mask_filter.py \
    --cvc-dir data/raw/CVC-ClinicDB \
    --etis-dir data/raw/ETIS-LaribPolypDB \
    --samples-dir data/samples/mask_to_bbox_filtrado
```

Para inspecionar visualmente os grupos de frames do ETIS definidos em
`groups.json`:

```bash
python src/data_prep/view_etis_sequences.py
```

Esse comando cria uma folha de contato por grupo e uma galeria HTML em
`data/samples/etis_sequence_review`. É possível substituir os caminhos com
`--images-dir`, `--masks-dir` e `--out-dir`.

Os scripts e módulos estão em `src/data_prep/`; os utilitários compartilhados
ficam em `src/data_prep/core/`. As decisões que levaram às regras de caixas e
grupos estão no [registro de decisões](decisions_log.md).
