# Referências

## Artigo base

TEIXEIRA, Davi de Jesus; OLIVEIRA, Carlos Eduardo Gonçalves de; LIMA, Gustavo
Novack Viana; SANTOS, Rian de Souza; FRANCO, Ricardo Augusto Pereira.
**Otimização de Modelos de Visão Computacional via Quantização para Detecção de
Pólipos em Tempo Real.** In: Simpósio Brasileiro de Computação Aplicada à Saúde
(SBCAS), 26., 2026, Ouro Preto/MG. Anais [...]. Porto Alegre: Sociedade
Brasileira de Computação, 2026. p. 740–751. ISSN 2763-8952.
DOI: https://doi.org/10.5753/sbcas.2026.21502.

Publicado em 01/06/2026. Página do artigo:
https://sol.sbc.org.br/index.php/sbcas/article/view/42805

O PDF não é versionado neste repositório (a página do SOL não informa licença
de reuso).

## O que o projeto herda do artigo

| Item                                                       | Artigo      | Onde está no projeto                                                    |
| ---------------------------------------------------------- | ----------- | ----------------------------------------------------------------------- |
| Fontes de dados e total de 1.808 imagens únicas            | Seção 3.1   | `src/data_prep/consolidate_dataset.py`, `validate_dataset.py`           |
| Split 80/10/10 por imagem: 1446 / 181 / 181                | Seção 3.1   | `--split random`; `src/data_prep/core/split.py` (`RATIOS`, `SEED`)       |
| Pesos pré-treinados no COCO e fine-tuning                  | Seção 3.2   | `train_yolo.py` (`MODEL_MAP`)                                           |
| Variantes n, m, xl; YOLOv9 como t, m, e                    | 3.2, nota 1 | `train_yolo.py` (`MODEL_MAP`); o projeto treina só n e m (ver abaixo)   |
| 640×640, 100 épocas, batch 16, Adam (lr 1e-3), cosine      | Seção 3.3   | `train_yolo.py` (`TRAIN_HPARAMS`)                                       |
| Quantização FP16 via TensorRT, modelo base mantido à parte | Seção 3.3   | `quantize_tensorrt.py`                                                  |
| FPS = imagens processadas / tempo total de execução        | Seção 3.4   | `benchmark.py` e `benchmark_mem.py` (`measure_fps`); ver abaixo         |
| Limiar de 60 FPS (orçamento de 100 ms, Kader et al. 2026)  | Intro, 3.4  | `benchmark.py`, `benchmark_mem.py`, `plot_results.py` (`FPS_THRESHOLD`) |
| Precisão, Recall e mAP@0.5 com IoU ≥ 0.5                   | Seção 3.4   | `benchmark.py` (`evaluate_metrics`)                                     |

Na interface atual de preparação, `whole-mask` corresponde à interpretação
baseline descrita abaixo e `components` à variante do projeto. A divisão do
artigo é `--split random`; `--split grouped` é uma alternativa do projeto para
manter sequências de CVC e ETIS no mesmo split. O validador compara as contagens
de referência com `--reference`.

## Onde o projeto diverge ou o artigo não especifica

Status:
**baseline (interpretação)** = `whole-mask` segue a nossa leitura do artigo neste ponto, que não é confirmada;
**variante do projeto** = `components` aplica as regras adicionais descritas abaixo;
**não especificado** = o artigo não informa, e o projeto fixou um valor;
**interpretação** = o artigo é ambíguo e o projeto adotou uma leitura;
**desvio de escopo** = o projeto não cobre algo que o artigo cobre.

| Ponto                               | O que o artigo diz                                                                       | O que o projeto faz                                                                                                                                                                                                 | Status                                         |
| ----------------------------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| Caixas do CVC-ClinicDB e ETIS-Larib | Geradas a partir das coordenadas extremas de cada máscara (Seção 3.1)                    | `whole-mask`: uma caixa pelos extremos de toda a máscara. `components`: uma caixa por contorno externo, `MIN_CONTOUR_AREA_PX = 2` (entrada 004). O texto não diz se "cada máscara" é a imagem inteira ou cada componente | baseline (interpretação) / variante do projeto |
| Caixas do HyperKvasir               | Usa as caixas fornecidas                                                                 | `whole-mask`: todas as caixas do JSON. `components`: descarta a caixa 100% contida em outra (entrada 003)                                                                                                           | baseline fiel / variante do projeto            |
| Filtragem de ruído                  | Não descreve                                                                             | Só em `components` (entradas 003 e 004)                                                                                                                                                                             | variante do projeto                            |
| Total de caixas                     | Não informa                                                                              | `whole-mask`: 1879. `components`: 1917                                                                                                                                                                              | não especificado                               |
| Seed e divisão                      | Descreve split aleatório por imagem, sem seed nem lista de imagens                       | `--split random` usa seed 42 e mantém a divisão igual entre estratégias. `--split grouped` mantém grupos de frames juntos; é alternativa do projeto                                                               | não especificado                               |
| Variantes treinadas                 | n, m e xl de cada modelo                                                                 | Só n e m. O xl não foi treinado por limite de VRAM da GPU de treino (12 GB)                                                                                                                                         | desvio de escopo                               |
| Medição do FPS                      | Imagens processadas / tempo total de execução; 60 FPS como requisito de inferência       | Duas medições: `benchmark.py` (inclui leitura do disco) e `benchmark_mem.py` (imagens em memória), entrada 006                                                                                                      | interpretação                                  |
| Protocolo de FPS                    | Não menciona aquecimento, repetições, desvio, sincronização da GPU nem ordem das imagens | Todas as imagens de teste por rodada, 10 chamadas e uma passada completa de aquecimento, 5 rodadas (padrão) com média e desvio, sincronização da GPU após cada chamada                                              | não especificado                               |
| Parâmetros de predição e validação  | Não informa limiares de confiança e IoU; Precisão e Recall sem ponto de confiança        | Padrões do Ultralytics em `predict` e `val`; Precisão e Recall vêm de `box.mp` e `box.mr`                                                                                                                           | não especificado                               |
| Parâmetros de treino e exportação   | Não informa `seed`, `patience`, `workspace`, `simplify`                                  | `seed=42`, `patience=0` (sem early stopping), `workspace=4`, `simplify=True`                                                                                                                                        | não especificado                               |
| Versões de software                 | Cita apenas o TensorRT Developer Guide 10.0.1                                            | Versões de Ultralytics, torch, TensorRT e CUDA ainda não registradas (ver "Ambiente do projeto")                                                                                                                    | não especificado                               |
| Hardware                            | Treino numa RTX 4090; inferência numa RTX 3070                                           | Ver "Ambiente do projeto"                                                                                                                                                                                           | diferença de ambiente                          |

## Ambiente do projeto

| Etapa      | Artigo                                                           | Projeto                                                         |
| ---------- | ---------------------------------------------------------------- | --------------------------------------------------------------- |
| Treino     | RTX 4090 (24 GB), Intel Core i9-13900K, 64 GB de RAM             | RTX 3060 (12 GB), Ryzen 5 5600, 16 GB de RAM (2×8 GB, 3200 MHz) |
| Inferência | Notebook com RTX 3070 (8 GB), Intel Core i7-11800H, 16 GB de RAM | Notebook com RTX 3050 (6 GB) e Intel Core i5-13450HX            |

A GPU de inferência do projeto é inferior à do artigo. A CPU do projeto é mais
recente que a do artigo, o que pode favorecer o FPS de modelos pequenos com
batch 1. Os valores absolutos de FPS não são diretamente comparáveis; compare o
comportamento relativo (ganho do FP16, ordem entre os modelos).

Versões de Ultralytics, torch, TensorRT e CUDA: **a registrar** (saem do
`training_env.json` do treino e do bloco `ambiente` do `quant_manifest.json`).

## Datasets: fontes, licenças e termos de uso

| Dataset      | Termos de uso / licença                                                                                                                                                                                                                                                               | Citação exigida                                                                                                                                                                                                                                                         |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| HyperKvasir  | Termos de uso do site da Simula: toda publicação que use o dataset ou relate resultados baseados nele deve citar o artigo de Borgli et al. (2020). Nenhuma licença é citada nesses termos; o projeto não afirma uma licença específica                                                | Borgli et al. (2020), _Scientific Data_, 7(1):283. https://www.nature.com/articles/s41597-020-00622-y                                                                                                                                                                   |
| CVC-ClinicDB | Uso restrito a pesquisa e educação; proibido para fins comerciais. Imagens da pasta `Original`: propriedade do Hospital Clínic de Barcelona. Imagens da pasta `Ground Truth`: propriedade do Computer Vision Center, Barcelona. Fonte: https://polyp.grand-challenge.org/CVCClinicDB/ | Bernal, J., Sánchez, F. J., Fernández-Esparrach, G., Gil, D., Rodríguez, C., & Vilariño, F. (2015). WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians. _Computerized Medical Imaging and Graphics_, 43, 99-111. |
| ETIS-Larib   | A cópia usada (Kaggle, usuário Nguyen Vo Quoc Duong, https://www.kaggle.com/datasets/nguyenvoquocduong/etis-laribpolypdb) não traz licença nem referência. Termos de uso não verificados                                                                                              | Não determinada. O artigo cita Huang, Wu e Lin (2024); a fonte original e a equivalência da cópia do Kaggle com a usada no artigo (196 imagens) não foram verificadas                                                                                                   |

Os datasets não são versionados neste repositório. Quem for reproduzir o
trabalho deve obtê-los das fontes e respeitar os termos acima. O uso do
CVC-ClinicDB neste projeto é acadêmico.

## Software

- Ultralytics YOLO: licença AGPL-3.0, conforme a página do projeto (indicada
  para pesquisa acadêmica, projetos pessoais e código aberto cujo código-fonte
  completo seja divulgado). Se o repositório for publicado, avaliar a
  compatibilidade com essa licença.

## Referências do artigo usadas diretamente

Reproduzidas como aparecem na lista de referências do artigo:

- Borgli, H.; Thambawita, V.; Smedsrud, P. H.; Hicks, S. et al. (2020).
  HyperKvasir, a comprehensive multi-class image and video dataset for
  gastrointestinal endoscopy. _Scientific Data_, 7(1):283.
- Bernal, J.; Sánchez, F. J.; Fernández-Esparrach, G.; Gil, D.; Rodríguez, C.;
  Vilariño, F. (2015). CVC-ClinicDB. (Citação completa exigida pelo dataset:
  ver "Datasets".)
- Huang, C.-H.; Wu, H.-Y.; Lin, Y.-L. (2024). ETIS-Larib Polyp DB.
- Jocher, G.; Qiu, J.; Chaurasia, A. (2023). Ultralytics YOLO.
- Kader, R.; Hassan, C.; Lanas, A. et al. (2026). A novel cloud-based artificial
  intelligence for real-time detection of colorectal neoplasia: a randomized
  controlled trial (EAGLE). _npj Digital Medicine_, 9(84).
