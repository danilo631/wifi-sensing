# Câmeras e projeção 2D sobre a parede

A projeção é uma sobreposição no vídeo. A parede da imagem principal serve de
superfície para o desenho. O programa não mede profundidade nem descobre de que
lado da parede surgiu uma variação de rádio. Use apenas em ambiente controlado
com o consentimento das pessoas dos dois lados.

| Cor | Origem | Limite |
|---|---|---|
| Verde | MediaPipe na câmera principal | Até 33 pontos visíveis por pessoa |
| Ciano | MediaPipe na câmera 2, com visão da outra área | Até três esqueletos, sem identificação |
| Laranja | Rede local de pose, entrada exclusivamente CSI | Até 17 pontos de uma pessoa, experimental |

A ideia de combinar câmera, CSI e avaliação de 17 articulações tem como
referência o [RuView](https://github.com/ruvnet/RuView). O extrator de
janelas, a rede e a projeção são implementações deste projeto. Nenhum peso de
pose Wi-Fi acompanha a instalação. Não extrapole métricas de outros projetos
para seu ambiente.

O [guia do painel](painel.md) mostra como marcar quatro cantos em perspectiva,
alternar a projeção automaticamente e reproduzir vídeo e CSI juntos.
Na interface, **Modo da sessão** e **Parede** ficam na aba **Projeção**.

## Ver a projeção com duas câmeras

Após instalar o pacote, execute `wifisense-gui`. Use a câmera principal de frente
para a parede e a segunda com visão direta da pessoa. Preencha **Câmera 2**,
deixe o modo **Normal** e clique em **Iniciar captura**. A porta serial é
opcional para essa visualização. Ao conectar o ESP32, acompanhe também o
estado de movimento. Nos primeiros 101 pacotes, mantenha o ambiente imóvel
para calibrar esse detector independente.

```bash
python -m wifisense --camera 0 --reference-camera 1 --wall-box auto --serial-port COM4
python -m wifisense --camera 0 --reference-camera rtsp://192.168.1.21:554/live --wall-box 0.2,0.1,0.8,0.9 --mirror
```

- O índice 0 costuma ser a webcam padrão. Use 1 ou 2 para câmeras USB e
  placas de captura que aparecem como webcams. Em Linux, também vale
  `/dev/video0`. Para câmeras IP, use o URL direto do vídeo HTTP(S)/MJPEG ou
  RTSP(S). O codec e o protocolo dependem do OpenCV instalado. Evite
  credenciais em argumentos do terminal ou registros.
- Em **Parede**, use `auto` para projetar no maior componente de parede
  segmentado, desde que ocupe pelo menos 10% do quadro. O desenho dos membros
  é recortado pela máscara. A região pode oscilar com iluminação e oclusões.
- Para manter o enquadramento fixo, informe `x1,y1,x2,y2` com ponto decimal.
  Por exemplo, `0.2,0.1,0.8,0.9` reserva de 20% a 80% da largura e de 10% a 90%
  da altura a partir do canto superior esquerdo. Essa opção independe da
  segmentação. Ajuste o retângulo à proporção da câmera 2 e use **Espelhar
  projeção** se necessário. A transformação escala e desloca coordenadas 2D.
- Com **Câmera 2** preenchida e o campo da parede vazio, a interface registra
  os pontos da referência sem desenhar a projeção. Na CLI omita `--wall-box`.
- Para reproduzir duas gravações de taxa constante iniciadas no mesmo instante,
  use `python -m wifisense --camera frente.mp4 --reference-camera lado.mp4 --wall-box auto`.
  Não misture vídeo gravado com serial ao vivo ou outra fonte ao vivo.
  Sem CSV de replay, o vídeo principal começa em zero. A opção
  `--reference-offset-ms` soma um deslocamento ao tempo inicial do segundo
  vídeo. Use um valor positivo se ele começou depois do principal, ou
  negativo se começou antes. O tempo usa o índice e o FPS nominal.
- A tolerância padrão é 100 ms, ajustável por `--sync-tolerance-ms`.
  As câmeras ao vivo usam o instante de chegada ao OpenCV. Diferenças de
  latência entre IP e USB podem prejudicar os rótulos. Quadros secundários
  fora da tolerância ou já usados não geram pose.

## Treinar a estimativa por CSI

Mantenha o roteador, o canal, o ESP32 e o enquadramento da referência fixos.
Procure posicionar o enlace Wi-Fi de modo que atravesse a área de teste.
Durante a coleta a câmera de referência precisa ver a área inteira. Com duas
câmeras, a segunda fornece os rótulos. Com apenas uma, aponte a principal
diretamente para a área durante o treino. Filmar só uma parede não produz
rótulos de pessoas ocultas.

1. Na interface, selecione a porta serial e um dos quatro modos abaixo.
   Faça uma captura separada para cada modo. Use **Parar** ou `q` entre
   capturas. Na CLI, por exemplo,
   `python -m wifisense --camera 0 --reference-camera 1 --serial-port COM4 --pose-session train-person --wall-box auto`.
2. Grave várias sessões por condição, em momentos diferentes. Varie posição e
   postura, inclua períodos imóveis, alterne a ordem das condições e repita
   o repertório na validação. Nunca copie uma gravação de treino para validar.
3. Clique em **Treinar pose** ou execute `wifisense-pose`. O comando lê
   `runs/*/observations.csv`. Para outro diretório, use
   `wifisense-pose --runs dados --output modelos/pose.pt --epochs 60`.
   **Treinar cena** continua sendo o classificador separado de objetos e paredes.

| Modo | Cena | Uso |
|---|---|---|
| `train-person` | Exatamente uma pessoa visível | Ajustar pesos |
| `train-empty` | Área vazia confirmada por quem grava | Ajustar pesos |
| `validation-person` | Uma pessoa, nova gravação | Medir sensibilidade e erro de pose |
| `validation-empty` | Área vazia, nova gravação | Medir falsos positivos |

São exigidos ao menos 30 exemplos válidos por modo. Esse mínimo verifica o
funcionamento do treino, sem garantir diversidade. Uma detecção perdida em
modo pessoa é ignorada. No modo vazio, descarte sessões com entrada de pessoas.
Com múltiplas poses ou menos de oito pontos, incluindo os dois ombros e
quadris, um quadro positivo não entra no treino.

### Critérios experimentais de validação

A rede usa oito pacotes consecutivos anteriores ou simultâneos ao instante
da câmera de referência. O último deve estar dentro da tolerância, com
intervalos positivos de até 200 ms e canal constante. Cada pacote fornece
32 amplitudes interpoladas e normalizadas, log da norma e RSSI. A padronização
usa apenas o conjunto de treino. Uma camada compartilhada codifica pacotes e a
rede usa a sequência em ordem para estimar presença, visibilidade e coordenadas.

A inferência exige escore de presença de pelo menos 0,80, oito articulações
com escore de visibilidade de pelo menos 0,50 e os quatro pontos do tronco.
Janelas com valor quadrático médio padronizado acima de 16 são rejeitadas.
Esses escores não são probabilidades calibradas. Uma variação de CSI, por si
só, nunca aciona o desenho de um esqueleto.

A avaliação considera acerto de articulação quando o erro euclidiano em
coordenadas normalizadas é no máximo 20% da distância entre o centro dos
ombros e o dos quadris. Pontos visíveis na referência e omitidos pela rede
contam como erro. Para habilitar a projeção, exigimos simultaneamente:

- sensibilidade mínima de 65% e especificidade mínima de 85% para exibir pose,
- PCK@20 de pelo menos 50% e pelo menos cinco pontos percentuais acima de
  repetir a pose média do treino.

Esses cortes são escolhas experimentais do projeto. Se a validação bloquear
a projeção, confira sincronização, diversidade e qualidade dos exemplos. O
treino informa o caminho do modelo salvo. Quando já existe um modelo, uma
nova tentativa bloqueada recebe sufixo `.blocked.pt` para preservar o anterior.
Confira qual modelo corresponde ao ambiente atual. Uma aprovação local ainda
requer teste independente, especialmente após mudar antenas ou móveis.

### Projetar sem a câmera 2

Depois de validar o modelo, deixe a câmera principal voltada para a parede,
limpe o campo **Câmera 2**, selecione **Projetar via CSI** e mantenha a porta
do ESP32. Na CLI use:

```bash
python -m wifisense --camera 0 --serial-port COM4 --pose-model runs/models/csi_pose.pt --wall-box auto
```

O modelo recebe somente CSI. A câmera principal fornece a imagem, sua análise
visual e, no modo automático, a máscara da parede. Nada confirma que a pessoa
está atrás da parede. Pessoas na frente, interferências e mudanças de ambiente
podem induzir estimativas falsas. Uma área sem desenho não confirma sala vazia.

## Conferir os dados

Em `runs/<sessão>/observations.csv`, os pontos originais ficam em
`skeletons_json` e `reference_skeletons_json`. Campo de referência vazio
significa ausência de quadro pareado. `[]` indica que não houve pose naquele
quadro. `projection_source` registra a origem selecionada e
`projected_skeletons_json` os pontos calculados antes da regra de exibição.
Consulte `projection_visible` para saber se o desenho foi liberado. O índice
corresponde ao MediaPipe. O subconjunto Wi-Fi usa nariz, olhos, orelhas,
ombros, cotovelos, punhos, quadris, joelhos e tornozelos.

`wifi_presence_score` registra a saída de presença do modelo local e
`motion` o detector independente. Os campos `pose_session`, `pose_csi_ns`,
`pose_input_json` e `pose_target_json` identificam os exemplos supervisionados.
Os alvos são anteriores ao espelhamento e à projeção. A câmera 2 não gera
um segundo arquivo de vídeo. Os pontos e o vídeo anotado podem revelar
informações pessoais. Mantenha as capturas locais sob acesso restrito.
