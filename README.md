# realtime-polyp-detection-yolo

Reprodução da metodologia do artigo "Otimização de Modelos de Visão
Computacional via Quantização para Detecção de Pólipos em Tempo Real"
(Teixeira et al., ver `docs/references.md`) — variantes do YOLOv8, YOLOv9
e YOLOv11, com e sem quantização FP16 via TensorRT, avaliadas contra o
limiar de 60 FPS.

O projeto roda em **dois modos**, que compartilham todo o código (mesmo split,
mesmo treino, mesma quantização, mesmo benchmark) e diferem só na geração das
caixas do ground truth:

| Modo       | Como ativar  | O que é                                                   |
| ---------- | ------------ | --------------------------------------------------------- |
| `projeto`  | sem flag     | contorno por componente + filtros de ruído (nossa versão) |
| `baseline` | `--baseline` | nossa interpretação do artigo, sem nenhum filtro          |

Detalhes e justificativa na seção [Modos](#modos-projeto-e-baseline).

## Estrutura

```
realtime-polyp-detection-yolo/
├── configs/
│   └── project_config.yaml      # caminhos e hiperparâmetros de referência
│
├── data/
│   ├── raw/                     # datasets baixados, sem mexer
│   ├── processed/
│   │   ├── projeto/             # dataset do modo projeto (images/, labels/, data.yaml, mode.txt)
│   │   └── baseline/            # dataset do modo baseline (mesma estrutura)
│   └── samples/                 # amostras pequenas pra teste rápido
│
├── src/
│   ├── data_prep/
│   │   ├── mask_to_bbox.py            # conversão de máscara -> bbox (isolada, testável sozinha)
│   │   ├── consolidate_dataset.py     # une os 3 datasets, gera os splits (--baseline)
│   │   ├── validate_dataset.py        # valida o dataset contra a contagem oficial do modo (--baseline)
│   │   ├── verify_mask_filter.py      # confere o filtro de ruído do mask_to_bbox (CVC/ETIS, modo projeto)
│   │   └── scan_multibox_sources.py   # inventário bruto de imagens com mais de 1 pólipo (sem filtro)
│   │
│   ├── training/
│   │   └── train_yolo.py         # fine-tuning (--variants, --seed, --imgsz); manifesto incremental
│   │
│   ├── optimization/
│   │   └── quantize_tensorrt.py  # exportação FP16 via TensorRT; registra versões e GPU no manifesto
│   │
│   ├── evaluation/
│   │   ├── benchmark.py          # FPS (disco, várias rodadas, média ± desvio) + Precisão/Recall/mAP@0.5
│   │   ├── benchmark_mem.py      # FPS (imagens em memória, mesmo protocolo), sem métricas
│   │   └── plot_results.py       # gráficos de FPS (com barras de desvio) e trade-off mAP x FPS (--suffix)
│   │
│   ├── enhancement/               # Fase 7 — ainda não implementado
│   │   ├── preprocessing.py
│   │   └── postprocessing.py
│   │
│   └── inference/
│       └── video_demo.py          # demonstração final em vídeo, ainda não implementado
│
├── results/
│   ├── audit/                      # logs da auditoria de bboxes
│   ├── checkpoints/<modo>/         # pesos .pt treinados, engines .engine (TensorRT FP16) e manifestos
│   ├── tables/<modo>/              # CSV de resultados (table1_results.csv, table1_mem.csv)
│   ├── figures/<modo>/             # gráficos gerados
│   └── logs/                       # logs automáticos dos benchmarks (tela + arquivo)
│
├── notebooks/                      # exploração livre
├── docs/
│   ├── decisions_log.md            # registro do que foi tentado/funcionou/não funcionou
│   └── references.md               # citação do artigo base e parâmetros herdados dele
├── pipeline.py                     # roda tudo em sequência (--baseline para o outro modo)
└── requirements.txt
```

## Instalação

```bash
pip install -r requirements.txt --break-system-packages
```

TensorRT não entra no requirements.txt porque depende da GPU/driver de
cada máquina — instalar separado, só na hora de rodar a quantização.

## Modos: projeto e baseline

O artigo descreve a geração das caixas e o protocolo de FPS de forma que deixa
margem para interpretação, e o projeto faz algumas escolhas próprias. Para
medir o efeito de cada uma, os dois modos existem lado a lado. O que muda:

| Etapa                     | `baseline` (interpretação do artigo)                        | `projeto` (padrão)                                                    |
| ------------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------- |
| CVC-ClinicDB e ETIS-Larib | **uma** caixa por imagem, com os extremos de toda a máscara | uma caixa por contorno externo, descartando contornos de área < 2 px² |
| HyperKvasir               | todas as caixas do JSON (label `polyp`), como vieram        | descarta a caixa 100% contida em outra da mesma imagem                |
| Total de caixas           | 1879 (1071 + 612 + 196)                                     | 1917 (1063 + 646 + 208)                                               |

O que **não** muda: as 1808 imagens, o split 80/10/10 por imagem com seed 42
(1446/181/181), os hiperparâmetros de treino, a quantização FP16 e o benchmark.
Como os filtros removem caixas e não imagens, a divisão treino/val/teste é
idêntica nos dois modos.

"Extremos da máscara inteira" é a nossa interpretação do artigo (Seção 3.1),
que fala em coordenadas extremas da máscara sem detalhar o caso de várias
lesões. O baseline é uma leitura plausível, não uma reprodução confirmada.
Só 60 das 1808 imagens (4 das 181 de teste) têm caixas diferentes entre os
modos, então diferenças de mAP entre eles não são distinguíveis de ruído no
teste completo; os modos devem ser lidos como análise de sensibilidade, não
como melhoria demonstrada. A motivação, as alternativas e a validação estão em
`docs/decisions_log.md` (entrada 007).

Cada modo grava tudo em pastas próprias (`data/processed/<modo>`,
`results/checkpoints/<modo>`, `results/tables/<modo>`, `results/figures/<modo>`),
então um nunca sobrescreve o outro. O `consolidate_dataset.py` grava um marcador
`mode.txt` no dataset, e o `validate_dataset.py` confere se ele bate com a flag.

## Como testar antes de rodar tudo

Antes de rodar o pipeline inteiro em cima do dataset completo, vale testar
a conversão de máscara isolada em poucas imagens:

```bash
python src/data_prep/mask_to_bbox.py --image caminho/img.png --mask caminho/mask.png --out preview.png
```

Abre o `preview.png` gerado e confere se a caixa desenhada realmente está
em volta do pólipo.

## Preparação e auditoria do dataset

```bash
# modo projeto (padrão) -> data/processed/projeto
python src/data_prep/consolidate_dataset.py \
    --hyperkvasir data/raw/HyperKvasir \
    --cvc-clinicdb data/raw/CVC-ClinicDB \
    --etis-larib data/raw/ETIS-LaribPolypDB \
    --out data/processed
python src/data_prep/validate_dataset.py --data-dir data/processed/projeto

# modo baseline -> data/processed/baseline
python src/data_prep/consolidate_dataset.py \
    --hyperkvasir data/raw/HyperKvasir \
    --cvc-clinicdb data/raw/CVC-ClinicDB \
    --etis-larib data/raw/ETIS-LaribPolypDB \
    --out data/processed --baseline
python src/data_prep/validate_dataset.py --data-dir data/processed/baseline --baseline
```

O `--out` é sempre a pasta base (`data/processed`); o modo é acrescentado ao
caminho. O `validate_dataset.py` sai com código 1 se qualquer verificação
falhar, e cada modo tem a sua contagem oficial:

| Modo       | Imagens | Caixas | HyperKvasir | CVC-ClinicDB | ETIS-Larib |
| ---------- | :-----: | :----: | :---------: | :----------: | :--------: |
| `projeto`  |  1808   |  1917  |    1063     |     646      |    208     |
| `baseline` |  1808   |  1879  |    1071     |     612      |    196     |

Para conferir que os dois modos usam as mesmas imagens em cada split:

```bash
for s in train val test; do
  diff <(ls data/processed/projeto/images/$s) <(ls data/processed/baseline/images/$s) && echo "$s: idêntico"
done
```

Outras ferramentas de auditoria (independentes do modo):

```bash
# inventário bruto (sem filtro de área/label) das fontes originais, para
# identificar imagens com mais de 1 pólipo e triá-las visualmente
python src/data_prep/scan_multibox_sources.py \
    --hyperkvasir-dir data/raw/HyperKvasir \
    --cvc-dir data/raw/CVC-ClinicDB \
    --etis-dir data/raw/ETIS-LaribPolypDB \
    --out-logs-dir results/audit \
    --samples-dir data/samples/inventario_bruto

# verificação do filtro de ruído do mask_to_bbox no CVC e no ETIS (modo projeto)
python src/data_prep/verify_mask_filter.py \
    --cvc-dir data/raw/CVC-ClinicDB \
    --etis-dir data/raw/ETIS-LaribPolypDB \
    --samples-dir data/samples/mask_to_bbox_filtrado
```

No modo projeto, o ruído de bboxes é tratado em dois lugares: no
`mask_to_bbox.py`, que descarta contornos de máscara abaixo de
`MIN_CONTOUR_AREA_PX` (CVC-ClinicDB e ETIS-Larib), e no
`consolidate_dataset.py`, que descarta no HyperKvasir a bbox 100% contida em
outra da mesma imagem. O motivo, as evidências e a triagem dos casos de
múltiplos pólipos estão em `docs/decisions_log.md`.

## Rodando o pipeline completo

```bash
# modo projeto
python pipeline.py \
    --hyperkvasir data/raw/HyperKvasir \
    --cvc-clinicdb data/raw/CVC-ClinicDB \
    --etis-larib data/raw/ETIS-LaribPolypDB \
    --device 0

# modo baseline (mesma linha, mais a flag)
python pipeline.py \
    --hyperkvasir data/raw/HyperKvasir \
    --cvc-clinicdb data/raw/CVC-ClinicDB \
    --etis-larib data/raw/ETIS-LaribPolypDB \
    --device 0 --baseline
```

As etapas são: dados, validação, treino, quantização, benchmark,
benchmark_mem e gráficos (disco e memória). O pipeline imprime o modo e a semente
no início (`=== MODO: ... ===`) e usa as pastas do modo em todas as etapas.

Opções úteis do pipeline:

| Opção         | Efeito                                                                                               |
| ------------- | ---------------------------------------------------------------------------------------------------- |
| `--variants`  | variantes treinadas; padrão `n m` (o `xl` não é treinado, ver [Escopo](#escopo-e-desvios-do-artigo)) |
| `--imgsz`     | repassado ao treino, à quantização e aos benchmarks (padrão 640)                                     |
| `--seed`      | semente do treino; com valor diferente de 42, manifestos, tabelas e gráficos ganham `_s<seed>`       |
| `--rounds`    | rodadas de FPS por configuração nos benchmarks (padrão 5)                                            |
| `--workspace` | GB de workspace do TensorRT (padrão 4; reduzir em GPUs de 6 GB pode mudar o FPS)                     |

O pipeline presume uma única máquina. O engine TensorRT só vale para a GPU e a
versão do TensorRT em que foi gerado, e o `training_manifest.json` guarda
caminhos absolutos dos `.pt`. Se o treino e a inferência ocorrem em máquinas
diferentes, copie os `.pt`, ajuste os caminhos do manifesto e rode `quantize`,
`benchmark` e `benchmark_mem` na máquina de inferência (`--skip data validate train`).

Cada etapa também roda sozinha (chamando o script direto dentro de `src/`).
Use `--skip` pra pular etapa já feita, por exemplo pra só refazer o
benchmark reaproveitando um treino existente:

```bash
python pipeline.py --skip data validate train quantize ... [--baseline]
```

Os valores aceitos por `--skip` são `data`, `validate`, `train`, `quantize`,
`benchmark`, `benchmark_mem` e `plot`. Rodando um script sozinho, lembre de
passar as pastas do modo certo (por exemplo `--project results/checkpoints/baseline`
no treino), porque os padrões dos scripts não separam por modo.

## Treino

```bash
python src/training/train_yolo.py \
    --data data/processed/<modo>/data.yaml \
    --project results/checkpoints/<modo> \
    --variants n m [--seed 42] [--imgsz 640]
```

- O manifesto (`training_manifest.json`) é gravado a cada modelo concluído e
  mesclado com o existente. Um erro em um modelo (por exemplo, falta de memória)
  não interrompe os demais; o script sai com código 1 no fim, listando as falhas.
- Com `--seed` diferente de 42, as pastas e o manifesto ganham o sufixo `_s<seed>`
  (`training_manifest_s7.json`); os treinos da semente 42 não são tocados.
- `training_env.json` registra as versões de Ultralytics e torch, a GPU e os
  hiperparâmetros efetivos de cada execução.
- Treinar o nano com 2 ou 3 sementes é a forma de medir o ruído de treino:
  o teste tem só 181 imagens, e diferenças de alguns pontos de mAP entre
  execuções são esperadas.

## Quantização

```bash
python src/optimization/quantize_tensorrt.py \
    --manifest results/checkpoints/<modo>/training_manifest.json \
    --out-manifest results/checkpoints/<modo>/quant_manifest.json \
    [--workspace 4]
```

Exporte na máquina que fará o benchmark. Cada entrada do `quant_manifest.json`
registra `imgsz`, `workspace` e o ambiente (Ultralytics, torch, TensorRT, GPU).
Falhas de exportação são listadas no fim e o script sai com código 1; o manifesto
contém só os modelos que funcionaram. O "Base FP32" dos benchmarks é o `.pt`
(PyTorch) e o FP16 é o engine TensorRT, então o ganho do FP16 mistura o efeito
do runtime com o da precisão. Não há engine FP32 ainda.

## Benchmarks de FPS

Existem dois scripts de benchmark, na mesma pasta (`src/evaluation/`). Eles usam
os mesmos pesos `.pt` e engines `.engine` (lidos do `quant_manifest.json`) e só
diferem em **o que entra na medição de FPS**:

Protocolo (igual nos dois): cada rodada passa por **todas** as imagens de teste
(181), com FPS = imagens / soma dos tempos por chamada (Seção 3.4 do artigo). São
10 chamadas de aquecimento e uma passada completa descartada, depois `--rounds`
rodadas medidas (padrão 5), com sincronização da GPU após cada chamada. O CSV traz
média, desvio, mínimo, máximo, FPS por rodada, latência média e p95, e uma leitura
de clock, temperatura e potência da GPU ao fim das rodadas de cada configuração.
O log avisa se o desvio entre rodadas passa de 5% da média; nesse caso, descarte
a execução. A leitura de GPU é pontual: ela não detecta uma GPU presa em clock
baixo de forma constante, então confira o clock registrado contra o esperado.

| Script             | Entrada do `predict`         | O FPS inclui                                                               |          Métricas           |
| ------------------ | ---------------------------- | -------------------------------------------------------------------------- | :-------------------------: |
| `benchmark.py`     | caminho do arquivo da imagem | leitura e decodificação do JPEG + inferência                               |             sim             |
| `benchmark_mem.py` | array numpy já carregado     | só a inferência (pré e pós-processamento do Ultralytics, sem I/O de disco) | opcional (`--skip-metrics`) |

Por que os dois existem: o artigo define FPS como imagens processadas dividido
pelo tempo total de execução (Seção 3.4), sem dizer se a leitura do disco entra
na conta, e trata os 60 FPS como requisito de **inferência**, separado do
orçamento de 100 ms do pipeline completo. Como o texto é ambíguo, o projeto
reporta as duas interpretações. Detalhes na entrada 006 de
`docs/decisions_log.md`.

```bash
# FPS lendo do disco + Precisão/Recall/mAP@0.5 (tabela completa)
python src/evaluation/benchmark.py \
    --quant-manifest results/checkpoints/<modo>/quant_manifest.json \
    --data data/processed/<modo>/data.yaml \
    --out results/tables/<modo>/table1_results.csv \
    --test-images-dir data/processed/<modo>/images/test \
    [--rounds 5]

# FPS com imagens em memória (sem métricas: o model.val lê do disco nos dois
# scripts, então as métricas seriam as mesmas)
python src/evaluation/benchmark_mem.py \
    --quant-manifest results/checkpoints/<modo>/quant_manifest.json \
    --data data/processed/<modo>/data.yaml \
    --out results/tables/<modo>/table1_mem.csv \
    --test-images-dir data/processed/<modo>/images/test \
    --skip-metrics [--rounds 5]
```

O `--n-runs` das versões antigas foi substituído por `--rounds` (ainda é aceito,
mas ignorado com um aviso). Os FPS medidos pelo protocolo antigo (100 chamadas,
uma rodada) não são comparáveis com os atuais; não misture as duas tabelas.

Para os gráficos, use `--suffix` para disco e memória não se sobrescreverem:

```bash
python src/evaluation/plot_results.py --csv results/tables/<modo>/table1_mem.csv \
    --outdir results/figures/<modo> --suffix _mem
```

O gráfico de trade-off só é gerado se o CSV tiver mAP (o de memória, com
`--skip-metrics`, não tem).

Cada modo deve ser avaliado com o seu próprio `data.yaml` e a sua própria pasta
de teste: avaliar um modelo treinado em um modo contra o teste do outro misturaria
ground truths diferentes. Os dois scripts salvam um log da execução em
`results/logs/` (tela + arquivo).

## Escopo e desvios do artigo

- **xl não treinado.** O artigo usa n, m e xl; o projeto treina só n e m, porque a
  GPU de treino (RTX 3060, 12 GB) provavelmente não comporta o xl com batch 16.
  Os scripts de benchmark e quantização aceitam o xl se houver pesos, mas o
  `plot_results.py` desenha só Nano e Medium.
- **Split.** O split aleatório por imagem (seed 42) reproduz o protocolo descrito
  no artigo, mas o seed é do projeto. A EDA mostrou frames quase idênticos
  entre treino e teste (21 das 181 imagens de teste, 11,6%, têm um vizinho com
  distância de pHash ≤ 4 no treino, concentrados no CVC-ClinicDB), o que pode
  inflar as métricas. Um split por grupo de sequência é uma pendência.
- **Hardware.** Treino: Ryzen 5 5600, RTX 3060 12 GB. Inferência: notebook com
  RTX 3050 6 GB e i5-13450HX. O artigo usou RTX 4090 no treino e um notebook
  com RTX 3070 e i7-11800H na inferência. A GPU de inferência é inferior à do
  artigo; a CPU é mais forte, o que pode favorecer o FPS de modelos pequenos
  com batch 1.
- **Condições de medição.** O FPS é sensível ao estado físico do notebook: uma
  execução anterior com a GPU limitada (notebook em movimento) deu FPS 2,5 a
  3,5 vezes menores e foi invalidada. Meça na tomada, em modo de alto
  desempenho, com o notebook parado.
- **Não especificado pelo artigo (fixado pelo projeto).** Aquecimento,
  número de rodadas, sincronização da GPU, se a leitura do disco entra no FPS,
  limiares de confiança e IoU do `predict`. Precisão e Recall do Ultralytics são
  reportados num ponto de confiança escolhido por ele; o mAP@0.5 é a métrica
  mais comparável.

## Notas

- No artigo, o treino ocorreu numa RTX 4090 e o benchmark de inferência
  numa RTX 3070 — pra reproduzir os números da tabela fielmente, rodem
  `benchmark.py` no hardware de inferência-alvo, não no de treino. O hardware
  deste projeto é diferente do usado no artigo: os valores absolutos de FPS (e,
  em menor grau, as métricas) não são diretamente comparáveis. Compare o
  comportamento relativo, como o ganho percentual do FP16 sobre o FP32 e a
  ordem entre os modelos.
- YOLOv9 não tem nomenclatura n/m/xl oficial — usamos YOLOv9t/m/e como
  equivalentes, seguindo a nota de rodapé do artigo.
- Datasets (HyperKvasir, CVC-ClinicDB, ETIS-Larib) não vêm junto do
  repositório — baixem e apontem os caminhos nos argumentos.
- Parâmetros que o artigo não informa e o projeto fixou (`seed=42`,
  `patience=0`, `workspace=4`, `simplify=True`, versões de Ultralytics,
  TensorRT e CUDA) estão listados em `docs/references.md`.
- `configs/project_config.yaml` ainda não está conectado aos scripts, é só
  documentação de referência por enquanto.
- Os logs de `results/audit/*.txt` são versionados; amostras em
  `data/samples/` (incluindo as geradas pelo `scan_multibox_sources.py`),
  previews, checkpoints, engines e `results/logs/` não (ver `.gitignore`).
