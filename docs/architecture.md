# Arquitetura

O protótipo combina vídeo USB ou IP, segmentação local e amostras CSI de um ESP32
clássico ligado por USB ao notebook. A Intel AC 9462 não é usada como sensor
CSI.

## Fluxo disponível

1. **ESP32:** conecta ao ponto de acesso, recebe pacotes Wi-Fi, coleta CSI pela
   API do ESP-IDF e transmite os bytes I/Q pela serial USB.
2. **Câmera:** lê webcam, HTTP(S), RTSP(S) ou vídeo local via OpenCV. A segunda fonte opcional tem seu próprio detector de pose.
3. **Visão:** SegFormer B0/ADE20K segmenta paredes e regiões de classes
   conhecidas; um ponto marca o centro de cada componente conectado. MediaPipe
   Pose Lite estima pontos de imagem e profundidade relativa e desenha esqueletos para pessoas visíveis na
   câmera. Os landmarks normalizados são guardados em `skeletons_json`.
   A referência opcional fica separada em `reference_skeletons_json`.
4. **Sincronização ao vivo:** uma fila de um quadro descarta vídeo atrasado;
   timestamps monotônicos do notebook e do ESP32 (convertidos por um offset
   estimado no primeiro pacote serial) permitem associar cada quadro à amostra
   CSI mais próxima dentro da tolerância configurada.
5. **Registro:** grava `annotated.mp4` com pontos, esqueletos visíveis e estado
   da sincronização CSI, além das observações visuais e do CSV de CSI.
6. **Pré-processamento:** remove o prefixo de quatro bytes que
   a API marca como inválido, calcula a magnitude de cada par I/Q e associa
   cada quadro à amostra CSI mais próxima pelo tempo de chegada ao notebook.
   Cada pacote também registra RSSI, canal e noise floor, sem identificar
   dispositivos.
7. **Interface:** permite configurar stream/porta, visualizar a segmentação,
   iniciar/parar capturas e acompanhar a quantidade de amostras recebidas.
8. **Treino local:** redimensiona vetores CSI para 64 magnitudes e treina uma
   rede MLP experimental com RSSI, canal, noise floor e rótulos pseudo-visuais
   de objeto e parede. A validação reserva sessões inteiras e inclui accuracy
   balanceada.

9. **Pose via CSI:** uma rede de regressão usa oito pacotes de CSI por exemplo
   e aprende presença, visibilidade e 17 pontos a partir de uma câmera fixa.
   O instante da última amostra causal é registrado em `pose_csi_ns`, distinto
   da junção por proximidade em `synchronized.csv`. A captura de treino é
   explícita e não usa projeções como rótulos. Veja o [protocolo](pose.md).
10. **Projeção:** a referência ao vivo ou o modelo CSI validado determina a
    pose. O desenho usa retângulo, quadrilátero em perspectiva ou máscara de parede.
    A origem e os pontos projetados ficam em colunas próprias.

## Da captura ao painel

`camera.py` separa a leitura de arquivos da aquisição ao vivo. Cada leitor
ao vivo é dono do decodificador e fecha a conexão no mesmo fluxo de execução
que lê os quadros. `signal_buffer.py` compartilha o histórico limitado a
256 pacotes entre as implementações serial e de replay. O cálculo de
oscilações é opcional e usa seu próprio histórico limitado.

`FrameProcessor` em `pipeline.py` consulta o sinal e despacha a pose da
referência em paralelo à análise principal. `Fusion.resolve` produz os
alvos de treino e a geometria projetada antes de qualquer filtro de tela.
`tracking.py` associa pontos por fonte e suaviza o desenho com um filtro
de primeira ordem cuja frequência de corte aumenta com a velocidade.
`display.py` desenha a [vista escolhida](painel.md) e `recording.py`
grava em ordem. O Tk publica uma configuração imutável para a captura
e recebe a prévia mais recente por fila.

`drawing.py` concentra o desenho de articulações e a transformação da sala.
`dashboard.py` combina as duas vistas e mantém até 80 perfis normalizados
do sinal. `metrics.py` acumula totais por sessão em memória constante.
O modo sem vídeo mantém a gravação ordenada dos dados e dispensa o
codificador de imagens.

## Desempenho

O modo padrão executa as poses e a segmentação em paralelo. A opção de baixa
latência desacopla a segmentação da prévia ao vivo. A gravação ordenada em
segundo plano aguarda os rótulos do quadro correto antes de salvar o CSV.
Veja [captura assíncrona e latência](latency.md).

## Limites

O plano da imagem é 2D. A profundidade relativa dos pontos visuais não localiza pessoas em metros. A pose visual exige linha de
visão e pode falhar em cenas com várias pessoas. A pose CSI experimental
envolve apenas uma pessoa e não determina profundidade. Segmentação semântica não separa
necessariamente instâncias encostadas. O overlay CSI mostra o estado/delta do
pareamento; uma classe prevista pela rede CSI só aparece depois do treino local.
O ESP32 registra CSI e magnitudes I/Q. O projeto inclui um treinador local, mas
não distribui pesos pré-treinados para Wi-Fi sensing. Para treinar a rede, as
capturas sincronizadas precisam ser rotuladas, particionadas e avaliadas. O
número de subportadoras varia conforme o pacote recebido; o treinador interpola
os vetores para 64 features e calcula a normalização apenas com as sessões de
treino. A junção dos CSVs é feita em fluxo para limitar o uso de memória em
sessões longas.

Os timestamps do vídeo refletem chegada ao computador; os timestamps CSI são
convertidos do relógio monotônico do ESP32 com um offset estimado no primeiro
pacote recebido. A latência USB inicial permanece como erro de sincronização.
O leitor de câmera mantém somente o quadro mais recente, evitando acumular
atraso quando a inferência é lenta. O valor original `esp_timestamp_us` também
é guardado para análises temporais dentro do ESP32.

Os rótulos de treino são pseudo-rótulos do SegFormer e não substituem anotações
humanas. Os pesos treinados só são salvos depois que existem sessões com classes
e condições suficientes. Uma rede treinada com CSI não pode afirmar qual objeto
está atrás da parede nem produzir esqueleto: isso exigiria sensores, geometria,
datasets e validação que este hardware não oferece. BLE não é varrido durante o
CSI, pois Wi-Fi e Bluetooth dividem o único rádio 2,4 GHz do ESP32; a varredura
pode interromper a coleta CSI.
