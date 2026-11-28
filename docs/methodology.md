# Metodologia e escopo

## Estratégias de caixas: `components` e `whole-mask`

O artigo deixa margem de interpretação para a geração das caixas. Para uma
mesma opção `--split`, as duas estratégias usam o mesmo conjunto e a mesma
divisão de imagens; muda apenas a geração das caixas de ground truth.

| Fonte | `whole-mask` (interpretação baseline) | `components` (variante do projeto) |
| --- | --- | --- |
| CVC-ClinicDB e ETIS-Larib | Uma caixa por imagem, usando os extremos da máscara inteira. | Uma caixa por contorno externo; contornos com área menor que 2 px² são descartados. |
| HyperKvasir | Todas as caixas com label `polyp` do JSON. | Descarta uma caixa totalmente contida em outra caixa da mesma imagem. |
| Total de caixas | 1879 (1071 + 612 + 196). | 1917 (1063 + 646 + 208). |

Na versão atual de `data_prep`, esses nomes são valores da opção `--boxes`;
`baseline` e `projeto` são os nomes históricos usados no pipeline e em registros
anteriores. Para gerar a interpretação baseline, use `--boxes whole-mask`;
para a variante com filtros, use `--boxes components`.

“Extremos da máscara inteira” é a interpretação adotada para o baseline, não
uma reprodução confirmada: o artigo não detalha como tratar múltiplas lesões.
Somente 60 das 1808 imagens têm caixas diferentes entre as estratégias; no split
`random`, 4 dessas imagens estão entre as 181 imagens de teste. Portanto,
diferenças de mAP no teste completo devem ser lidas como análise de
sensibilidade, não como melhoria demonstrada. O
[registro de decisões](decisions_log.md), especialmente a entrada 007, reúne as
alternativas e evidências.

Com `--split random`, as duas estratégias usam as mesmas 1808 imagens e a mesma
divisão aleatória por imagem com seed 42, nas proporções 80/10/10 (1446/181/181).
Como as regras de caixa removem caixas, e não imagens, os arquivos de imagem em
cada split são idênticos.

Também existe `--split grouped`, que mantém sequências definidas em
`src/data_prep/groups.json` dentro de um único split. Os grupos são distribuídos
separadamente por fonte para manter proporções próximas de 80/10/10; por causa
dos tamanhos inteiros dos grupos, as contagens podem diferir das do split
aleatório. HyperKvasir não tem sequências configuradas e cada imagem fica como
um grupo individual. O manifesto registra a estratégia e o grupo de cada imagem.

## Medição de FPS

O artigo define FPS como imagens processadas divididas pelo tempo de execução e
apresenta 60 FPS como requisito de inferência, sem especificar se o tempo inclui
leitura das imagens. Por isso o projeto informa duas medições:

- `benchmark.py`: passa o caminho da imagem; o tempo inclui leitura/decodificação
  e inferência.
- `benchmark_mem.py`: carrega as imagens antes da medição; o tempo exclui I/O de
  disco, mas inclui o processamento do Ultralytics.

O protocolo detalhado e os comandos estão em [Execução](usage.md#benchmarks). A
entrada 006 do registro de decisões documenta a ambiguidade que motivou as duas
medições.

## Diferenças e limitações

- **Variantes:** o artigo considera n, m e xl. O padrão do projeto treina n e m,
  pois xl pode exceder a VRAM disponível com batch 16. Os scripts aceitam xl se
  houver recursos e pesos.
- **YOLOv9:** como não usa oficialmente a nomenclatura n/m/xl, são usados
  YOLOv9t, YOLOv9m e YOLOv9e como equivalentes, seguindo a nota do artigo.
- **Split:** `random` segue a divisão por imagem descrita, mas pode separar frames
  vizinhos de uma mesma sequência. A análise encontrou 21 de 181 imagens de teste
  com vizinho de distância pHash ≤ 4 no treino. `grouped` mantém juntas as
  sequências configuradas para CVC e ETIS; os resultados dependem da definição
  dos grupos em `groups.json`.
- **Hardware:** o hardware deste projeto difere do artigo. As taxas absolutas de
  FPS não são diretamente comparáveis; priorize diferenças relativas entre
  modelos e precisões.
- **Condições de medição:** FPS depende de temperatura, energia e carga externa.
  Uma execução anterior com a GPU limitada foi invalidada. Meça com o notebook
  conectado à tomada, em modo de alto desempenho e sem movimentá-lo.
- **Parâmetros definidos pelo projeto:** aquecimento, rodadas, sincronização da
  GPU, inclusão de I/O, limiares de confiança e IoU não são todos especificados
  pelo artigo. Precisão e recall são reportados no limiar escolhido pelo
  Ultralytics; mAP@0.5 é a métrica mais comparável.
- **FP16:** a comparação usa pesos `.pt` PyTorch para FP32 e engine TensorRT para
  FP16. O ganho observado combina o efeito da precisão e do runtime; ainda não
  há engine TensorRT FP32 para isolar esses efeitos.

Os parâmetros de referência e as versões adotadas estão em
[`references.md`](references.md).
