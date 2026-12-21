# Painel de câmera, projeção e CSI

## Primeiro teste sem sensores

Na raiz do projeto, depois da [instalação](../README.md#desenvolvimento), execute

```bash
python examples/panel_demo.py
```

Abra `runs/painel-demo.mp4`. A demonstração de 19 segundos usa pontos e
amplitudes **sintéticos**. Ela passa pelo mesmo desenho, associação de pontos,
filtro, projeção e detector de movimento do painel. Não abre câmeras, baixa
pesos ou mede a precisão da IA. Para repetir, passe outro destino, por exemplo
`python examples/panel_demo.py runs/painel-2.mp4`.

![Sala 3D em uma demonstração com três poses sintéticas](painel.jpg)

## Usar a câmera

Abra `wifisense-gui`. Em **Fontes**, informe o índice da webcam, URL do
stream ou vídeo local. Com uma câmera, escolha **Só pose** para começar sem
carregar o SegFormer. Se precisar de objetos ou parede automática, desmarque
essa opção. Inicie a captura. O seletor acima da imagem troca a visualização
da prévia e da gravação durante a sessão. Os campos das abas são lidos ao
iniciar uma nova captura.

| Vista | CLI e tecla | Conteúdo |
|---|---|---|
| Clássica | `--view classic` · 1 | Segmentação, objetos, pontos de pose e sincronização. Padrão da CLI |
| Câmera | `--view camera` · 2 | Cores originais, contornos, identificadores e sinal. Padrão da interface |
| Noturna | `--view night` · 3 | Contraste local por CLAHE e tons de verde aplicados à exibição |
| Sala 3D | `--view room` · 4 | Grade com giro e profundidade relativa da pose principal |
| Painel | `--view dashboard` · 5 | Câmera, sala 3D e histórico temporal de CSI no mesmo quadro |

O filtro noturno é digital. A inferência usa a imagem original. Para cenas
muito escuras, use iluminação ou uma câmera com sensor apropriado. Na sala,
mova **Giro da sala** ou use as teclas `a` e `d` na janela do OpenCV.
O eixo Z do MediaPipe tem origem nos quadris de cada pose. As projeções
ficam no plano da imagem. A grade é ilustrativa e as distâncias entre
pessoas e a parede não são medidas. Use `q` ou Esc para encerrar a janela
do OpenCV, ou **Parar** na interface.

```bash
python -m wifisense --camera 0 --view night --pose-only
python -m wifisense --camera 0 --view room --angle -30 --serial-port COM4 --rhythm --low-latency
```

## Comparar pose e sinal no mesmo quadro

![Painel com vídeo, sala e histórico de subportadoras sintéticas](monitor.jpg)

Selecione **Painel** e ajuste **Giro da sala**. Os painéis superiores usam
a mesma inferência de pose. A sala mantém a profundidade relativa da câmera
principal e mostra as projeções no plano da imagem. O quadro gravado mantém
a resolução da entrada mesmo ao trocar de vista.

```bash
python -m wifisense --camera 0 --reference-camera 1 --serial-port COM4 --wall-box auto --view dashboard --low-latency
```

O histórico inferior cobre os últimos dez segundos. A coluna da direita
representa o intervalo atual. A cada 125 ms, fica o último perfil de CSI
observado nesse intervalo durante a exibição. O tempo vem do pacote, de modo
que uma leitura repetida em vários quadros não preenche lacunas. As faixas
escuras indicam ausência de perfil válido na prévia. Elas podem ocorrer
também com vídeo lento, no início ou após uma troca de vista.

O painel normaliza a amplitude pela raiz da média dos quadrados de cada
pacote, interpola o perfil em 48 linhas e limita a escala visual a duas
vezes essa referência. Roxo indica amplitude relativa baixa e amarelo, alta.
Uma mudança do canal ou do conjunto de subportadoras limpa o histórico.
A posição vertical representa subportadoras, sem relação com localização
física. À direita aparecem a diferença de tempo entre as câmeras, o estado
do detector de movimento, o RSSI disponível e a idade do pacote em ms.

## Alternar entre a visão direta e a projeção

1. Com o consentimento de todos, fixe a câmera principal de frente para
   a parede e a câmera 2 com visão da área de referência. Use duas fontes
   ao vivo ou dois vídeos com início conhecido. A câmera 2 pode ser um celular
   via MJPEG ou um stream RTSP compatível com seu OpenCV.
2. Na aba **Projeção**, deixe **Normal** e clique em **Marcar parede na
   imagem**. O programa abre a principal, lê um quadro e libera a fonte.
   Clique nos cantos superior esquerdo, superior direito, inferior direito
   e inferior esquerdo. Ajuste com **Desfazer** e confirme em **Usar área**.
3. Marque **Projetar só sem detecção na principal** e escolha **Noturna**.
   Sem essa opção, as duas fontes podem aparecer juntas. Use **Espelhar
   projeção** para inverter a horizontal da referência.
4. Inicie a captura. Verifique se a pose verde desaparece quando a pessoa
   sai de vista e se a projeção ciano acompanha os movimentos vistos pela
   câmera 2. Confira o alinhamento nos extremos da parede e ajuste a área.

```bash
python -m wifisense --camera 0 --reference-camera 1 --pose-only --view night --on-occlusion --wall-box 0.58,0.14,0.94,0.22,0.94,0.88,0.58,0.97
```

A homografia leva os quatro cantos da imagem da referência aos quatro
pontos informados na principal. As coordenadas vão de 0 a 1 com origem no
canto superior esquerdo. O enquadramento da câmera 2 determina a escala.
Também funcionam o retângulo `0.2,0.1,0.8,0.9` e a opção `auto` com segmentação.

`--on-occlusion` é uma regra para o quadro inteiro. Qualquer pose ou região
de pessoa atual na principal oculta todas as projeções. Uma falha de
detecção também pode acionar a troca. Os números são independentes por
fonte e reiniciam em cada sessão. Eles não associam uma pessoa de uma
câmera à outra. Sem quadro pareado ou estimativa válida, a projeção some.

Para testar só com CSI como entrada da estimativa, remova a câmera 2 e
siga o [protocolo de treino e validação da pose](pose.md). O modelo local
aprovado estima até 17 pontos de uma pessoa. A sobreposição é laranja,
marcada como experimental. Nenhum modo deduz em qual lado da parede está
uma pessoa a partir de movimento, RSSI ou ausência de pose visual.

## Ler o painel

- O número junto à pose é temporário. A associação minimiza a distância
  entre pontos em comum, priorizando ombros e quadris. Pode haver trocas ao
  cruzar trajetórias. Um número pode ser recuperado em até 600 ms. Nenhum
  ponto ausente é preenchido pelo rastreador.
- `vis` é a média de visibilidade dos pontos retidos. O percentual da
  estimativa CSI no topo é a saída do classificador de presença. Nenhum dos
  dois indica a probabilidade de existir alguém atrás da parede.
- `flexao` e `estendida` usam os ângulos 2D dos joelhos disponíveis antes
  da projeção. A legenda fica ausente com pouca evidência ou ângulos mistos.
  Sentar e agachar podem produzir ângulos semelhantes.
- Em **CSI**, escolha a porta serial e a velocidade do firmware. Mantenha
  o local parado durante a calibração inicial. O gráfico mostra amplitudes
  normalizadas pelo pico de cada pacote. Quando faltam pixels, cada barra
  usa o máximo de um grupo. `1.2x limiar` relaciona o escore de movimento ao
  limiar de entrada. Sem pacote recente o gráfico fica vazio.
- **Analisar oscilações do CSI** precisa de ao menos quatro subportadoras e
  30 segundos de estabilidade após a calibração. Os ciclos por minuto são
  oscilações do enlace, sujeitas a ruído e interferência. O programa não
  mede batimentos cardíacos nem confirma respiração. Veja [sinais](signals.md).

## Reproduzir vídeo e CSI juntos

Use vídeo original de taxa constante e o CSV correspondente. Na aba **CSI**,
limpe a porta e escolha o arquivo. O tempo do primeiro quadro assume o
timestamp do primeiro pacote se o campo de início estiver vazio. Para
alinhar a uma captura conhecida, informe o instante do primeiro quadro
em nanossegundos no mesmo relógio do CSV. Use o primeiro `timestamp_ns` de
`observations.csv` apenas se o vídeo começar de fato nesse quadro.

```bash
python -m wifisense --camera frente.mp4 --reference-camera sala.mp4 --wall-box auto --csi-csv dados/csi.csv --video-start-ns 2500000000 --view camera --rhythm --no-display
```

Se os dois vídeos começaram em momentos diferentes, use **Início do vídeo 2
em ms** na aba **Projeção**. Informe `350` quando a segunda gravação começou
350 ms depois da primeira, ou `-350` se começou antes. Essa correção só se
aplica a arquivos. A tolerância na aba **CSI** vale para as duas câmeras e
para os pacotes de rádio. Ela determina a diferença máxima permitida
depois da correção. O padrão é 100 ms.

```bash
python -m wifisense --camera frente.mp4 --reference-camera sala.mp4 --reference-offset-ms 350 --sync-tolerance-ms 75 --wall-box auto --view dashboard
```

O replay percorre o CSV em ordem com memória limitada. O painel e a rede de
pose usam pacotes até o instante do quadro. Já `synchronized.csv` faz a
junção pela amostra mais próxima, que pode ser posterior. O CSV original permanece no local de origem. Evite usar
`annotated.mp4` como nova entrada de treino, pois contém gráficos e pode
repetir quadros. Mantenha replays da mesma captura fora da divisão entre
treino e validação.

## Resumo e gravação sem vídeo

Marque **Salvar dados sem gravar vídeo** em **Fontes** ou use `--no-video`.
A prévia funciona normalmente, sem abrir o codificador de MP4. A opção
`--no-display` desativa a janela. Com ambas, o processamento salva somente
os dados. Os CSVs ainda podem conter pontos corporais e sinais identificáveis.
Restrinja o acesso à pasta de saída.

Ao concluir a captura, abra **Resumo da sessão**. O arquivo `session.json`
guarda a duração entre o primeiro e o último quadro, FPS efetivo, latência
média ao vivo, contagem de quadros com pose ou projeção, perdas, reconexões
e cobertura de sincronização. Ele não inclui URLs, credenciais ou imagens.
As métricas de latência incluem o aquecimento. Para excluir os primeiros
quadros, use a [comparação de sessões](latency.md).

`reference.matched` e `csi.matched` contam os pareamentos disponíveis
durante a captura, mesmo quando não há pose. `csi.synchronized_rows` conta a
junção final usando todo o CSV. Essa contagem pode ser maior se um pacote
chegou depois do processamento do quadro. A cobertura mede sincronização,
sem avaliar a precisão dos esqueletos.

## Conferir as saídas

O vídeo `annotated.mp4` acompanha a vista selecionada. Em `observations.csv`,
as colunas anteriores continuam disponíveis. Os pontos visuais incluem
`z` relativo, quando disponível. Os pontos projetados têm `z` nulo.

| Coluna | Interpretação |
|---|---|
| `view`, `view_angle` | Vista e ângulo da sala no quadro |
| `tracks_json` | Fonte, número, postura e visibilidade de cada pose exibida, na ordem da detecção por fonte |
| `projection_visible` | 1 quando a regra de exibição liberou uma pose projetada. As coordenadas brutas ficam em `projected_skeletons_json` mesmo quando ocultas |
| `reference_delta_ms` | Tempo corrigido da câmera 2 menos o da principal. Vazio quando não há par |
| `capture_csi_delta_ms` | Diferença absoluta da amostra mais próxima disponível durante a captura |
| `csi_source` | `serial`, `csv` ou vazio |
| `rhythm_state`, `rhythm_cpm` | Estado e ciclos por minuto quando disponíveis |
| `reconnections` | Soma acumulada das reconexões bem-sucedidas das câmeras |

Use também as [métricas de latência](latency.md) e as recomendações de
[uso responsável](responsible-use.md). Mesmo na sala 3D, a sessão contém
pontos corporais que podem revelar informações pessoais.
