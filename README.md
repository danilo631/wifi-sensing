# WiFi Sensing

Projeto open source para pesquisar detecção e classificação experimental usando
variações do sinal Wi-Fi, com foco em modelos pequenos de rede neural.

> WiFi sensing não é equivalente a uma câmera: o sinal pode ajudar a inferir
> presença, movimento ou padrões aprendidos, mas a identificação de objetos
> depende dos sensores, do ambiente e dos dados disponíveis. A câmera neste
> protótipo fornece segmentação visual; ela não transforma RSSI em CSI.

## Testar o painel

Depois da [instalação](#desenvolvimento), abra a interface com
`wifisense-gui`. Para experimentar sem sensores nem pesos de IA, execute
`python examples/panel_demo.py` e assista a `runs/painel-demo.mp4`.
A demonstração usa articulações e amplitudes sintéticas.

![Painel com câmera, sala 3D e dez segundos de CSI sintético](docs/monitor.jpg)

Para acompanhar a câmera, as poses e as subportadoras ao mesmo tempo,
selecione **Painel** ou pressione `5` na janela do OpenCV. A opção
`--no-video` mantém a prévia e os dados da sessão sem gravar o MP4.
Ao terminar, veja **Resumo da sessão** ou abra `session.json` na pasta de saída.

```bash
python -m wifisense --camera 0 --serial-port COM4 --view dashboard --pose-only --no-video
```

O [guia do painel](docs/painel.md) explica as cinco vistas, a marcação
da parede na imagem, o giro da sala e o replay sincronizado. Para usar a
webcam com contraste noturno, ou projetar a segunda câmera quando nenhuma
pessoa estiver visível na principal, experimente os comandos abaixo.

```bash
python -m wifisense --camera 0 --view night --pose-only
python -m wifisense --camera 0 --reference-camera 1 --view night --pose-only --on-occlusion --wall-box 0.58,0.14,0.94,0.22,0.94,0.88,0.58,0.97
```

## Câmeras, CSI e projeção de esqueletos

Combine o ESP32 com webcam USB, câmera de rede ou celular. A imagem mostra
a pose da câmera principal em verde. Uma câmera de referência com visão do
outro lado da parede permite projetar em ciano os pontos que ela observa.
O modo experimental em laranja usa um modelo local de 17 articulações
treinado com CSI e rótulos visuais de uma pessoa. O modelo só é habilitado
se passar pela validação em sessões separadas.

**A projeção 2D não confirma presença atrás da parede.** Não há pesos de
pose Wi-Fi pré-treinados no repositório. Sem uma referência ou um modelo
aprovado, a captura mostra apenas a análise visual e o estado do sinal.

Depois da [instalação](#desenvolvimento), abra `wifisense-gui` ou use:

```bash
python -m wifisense --camera 0 --serial-port COM4
python -m wifisense --camera 0 --reference-camera 1 --wall-box auto --serial-port COM4
```

Consulte o [guia de câmeras, treino e projeção](docs/pose.md) para configurar
a área da parede, gravar as quatro modalidades de treino e validação,
interpretar as métricas e projetar pelo CSI sem a segunda câmera.

## Reduzir o atraso da câmera

Marque **Baixa latência** na interface ou execute:

```bash
python -m wifisense --camera 0 --serial-port COM4 --low-latency
```

A pose e o CSI acompanham os quadros processados enquanto a segmentação
de paredes e objetos roda em segundo plano, até cinco vezes por segundo.
O modo padrão analisa a cena a cada quadro. A prévia mostra a latência
e quantos quadros foram pulados. Veja [como comparar sessões e usar a API
assíncrona](docs/latency.md).

## Vários ESP32 e análise de oscilações

Use `wifisense-zones` para acompanhar movimento em vários enlaces simultâneos.
O monitor aceita também o formato `CSI_DATA` do ESP-CSI da Espressif.
A opção `--rhythm` procura oscilações lentas durante períodos estáveis e
inclui o gráfico no relatório offline.

```bash
wifisense-zones --port sala=COM4 --port cozinha=COM5 --seconds 60 --output-dir runs/casa
wifisense-motion --csv runs/casa/csi-sala.csv --rhythm --report sala.html
```

Cada zona representa um enlace de rádio. A frequência do sinal não confirma
respiração, presença ou localização. Veja o [guia de sensores, replay e
análise de oscilações](docs/signals.md) para testar sem hardware e consultar
os formatos suportados.

## Movimento por CSI sem câmera

Após instalar o projeto com `python -m pip install -e .`, execute a demonstração
sintética no terminal. No Windows PowerShell antigo, use
`python examples/motion_demo.py | Set-Content -Encoding ascii demo.csv` para gerar o CSV.

```bash
python examples/motion_demo.py > demo.csv
wifisense-motion --csv demo.csv --changes
```

A sequência esperada é `calibrando → estavel → movimento → estavel`.
Para dados reais, escolha uma das fontes abaixo. Feche outros programas que
estejam usando a porta antes de iniciar a leitura ao vivo.

```bash
wifisense-motion --port COM5 --baudrate 921600 --changes
wifisense-motion --csv data/sessao/csi.csv --calibration 100 > leituras.jsonl
```

Mantenha o ambiente parado nas primeiras 101 amostras válidas. A primeira
decisão vem na amostra 106. A saída JSON por linha contém o tempo em ns
(relógio do ESP32 ao vivo ou timestamp original do CSV), estado, distância
suavizada e limiar de entrada. Com `--changes`, só aparecem transições.
Avisos vão para stderr. Após 5 s sem pacotes válidos a leitura serial termina
com erro. Use `--record` para guardar o CSI bruto.

O detector compara perfis de pelo menos duas amplitudes normalizados pela norma
L2. O limiar é a mediana das distâncias em repouso mais o maior valor entre
0,03 e seis desvios absolutos medianos. A decisão usa a mediana das últimas
cinco diferenças e sai de movimento a 75% do limiar. Uma pausa acima de 1 s,
mudança de canal ou de subportadoras reinicia a calibração. Um perfil zerado
gera `sem_sinal`. Use uma captura com configuração e taxa estáveis.

A calibração ambiental foi inspirada no [RuView](https://github.com/ruvnet/RuView).
O algoritmo local é experimental. Interferência e mudanças de posição das antenas
também alteram o sinal. Estabilidade não exclui uma pessoa parada. Para avaliar
o desempenho, compare gravações rotuladas de repouso e movimento no mesmo local.

### Painel interativo e gravação

Gere um relatório com a demonstração acima ou faça uma captura pelo ESP32.
Escolha nomes novos para cada sessão. Os arquivos existentes são preservados.

```bash
wifisense-motion --csv demo.csv --report demo.html --changes
wifisense-motion --port COM5 --record captura.csv --report sessao.html --changes
```

Encerre a leitura serial com Ctrl+C e abra o HTML no navegador. Ele funciona
offline e contém dados que podem revelar padrões de atividade. O CSV inclui
pares I/Q e metadados. Se o relógio do ESP32 retroceder, o monitor insere
uma pausa artificial de pouco mais de um segundo para recalibrar no replay.
Essa pausa entra nas estatísticas. A taxa média inclui todas as pausas.

Clique nos gráficos ou arraste o controle para inspecionar uma amostra.
A reprodução avança 20 pontos por segundo, independentemente da taxa original.
O painel mostra até 4096 pontos e as primeiras 128 amplitudes de cada perfil.
Em sessões longas a visualização pode omitir eventos curtos. Os contadores
usam a sessão inteira. Cada entrada em movimento conta como um episódio.
O mapa representa subportadoras ao longo da captura e não indica posição física.

## Estrutura

```text
.
├── data/                  # Capturas locais ignoradas pelo Git
├── docs/                  # Arquitetura e limitações de hardware
├── firmware/esp32-csi/    # Firmware ESP-IDF para ESP32 clássico
├── src/wifisense/         # Captura, segmentação e sincronização
└── tests/                # Testes automatizados
```

## Desenvolvimento

Requer Python 3.10 ou superior. No Linux, confira se o Tk e as bibliotecas
gráficas do MediaPipe estão instalados (em Debian, `python3-tk` e `libgles2`).
Em Linux ou macOS, com Tk disponível, use

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
wifisense-gui
```

Em Linux sem tela, use `xvfb-run -a python -m pytest` para incluir o teste
da interface. No Windows/PowerShell, execute

```bash
python -m venv .venv
```

```bash
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\wifisense-gui.exe
```

PyTorch, MediaPipe e os modelos ocupam espaço. Na primeira captura com segmentação, os pesos do
SegFormer B0 são baixados pelo cache local do Hugging Face; o modelo MediaPipe
Pose Lite é baixado para cache local e validado por SHA-256. A inferência roda
no computador, sem enviar quadros a serviços externos. Em CPU, o SegFormer usa
entrada 320×320 e duas threads para reduzir latência. O MediaPipe estima até três
esqueletos por câmera com profundidade relativa por articulação. A precisão com várias pessoas no quadro não é garantida.

## Câmera USB, IP ou Android

Inicie a interface gráfica:

```powershell
.\.venv\Scripts\wifisense-gui.exe
```

A interface abre na vista **Câmera**. Selecione **Clássica** para ver a
segmentação da parede e os pontos dos objetos. Use **Noturna** para contraste
digital e **Sala 3D** para girar as poses. Cada vista usa a mesma captura e
preserva em `skeletons_json` os pontos anteriores à suavização da exibição.

Para usar o celular, instale um app de câmera IP que exponha um stream MJPEG (por exemplo, IP
Webcam), inicie o servidor e use o endereço mostrado pelo app:

```powershell
.\.venv\Scripts\python.exe -m wifisense --camera-url http://IP_DO_CELULAR:8080/video --serial-port COM4
```

Para esse exemplo, conecte o celular, notebook e ESP32 à mesma rede Wi-Fi. Pressione `q`
na janela de vídeo para encerrar. Para executar sem janela, adicione
`--no-display`. O programa cria uma pasta em `runs/` com `observations.csv`
e, ao concluir, `session.json`. O MP4 anotado é opcional. Com a serial,
a sessão também inclui `csi.csv` e, se houver pacotes válidos,
`synchronized.csv`.

O vídeo usa timestamps monotônicos de chegada ao OpenCV; o relógio monotônico do
ESP32 é convertido para o mesmo eixo usando o primeiro pacote serial como
referência. Um buffer de quadro único descarta imagens atrasadas para manter a
prévia ao vivo; a gravação preenche os intervalos entre quadros processados para
preservar a duração real. Na vista clássica, o vídeo anotado inclui os pontos da segmentação
(pessoas em vermelho), o esqueleto estimado pela câmera e o estado/delta da
amostra CSI sincronizada. O
pareamento usa o quadro e a amostra mais próximos dentro da tolerância
configurada; a latência inicial da serial significa que não é sincronização
física de precisão de laboratório.

## Firmware CSI no ESP32 clássico

Instale o ESP-IDF para o alvo ESP32. No terminal ESP-IDF, configure as
credenciais sem gravá-las no Git, compile e grave o firmware:

```powershell
idf.py -C firmware\esp32-csi set-target esp32
idf.py -C firmware\esp32-csi menuconfig
idf.py -C firmware\esp32-csi build
idf.py -C firmware\esp32-csi -p COM4 flash
```

Em `menuconfig`, preencha **WiFi Sensing → Wi-Fi network SSID / password**.
Depois de gravar, feche o monitor serial do ESP-IDF e inicie o programa Python
com a mesma porta COM. Use uma rede de 2,4 GHz acessível ao ESP32. O firmware
conecta ao ponto de acesso, habilita CSI/promiscuous mode e envia amostras I/Q
pela serial. O notebook conserva bytes I/Q, RSSI, canal e noise floor dos
pacotes recebidos; não registra SSID nem MAC de terceiros. Se o firmware marcar
o prefixo de quatro bytes como inválido, ele é excluído das magnitudes. A
sincronização percorre o CSV em fluxo para evitar
carregar a captura CSI inteira na memória. O número de subportadoras pode variar
entre pacotes; o treinador interpola cada vetor para 64 magnitudes e normaliza
as features localmente. Consulte também a
[documentação oficial de CSI do ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-guides/wifi-driver/wifi-vendor-features.html#wi-fi-channel-state-information-configure).

## Treinar a rede local de CSI

Na aba **Treino**, escolha **Treinar cena** depois de gravar sessões variadas.
A rede pequena aprende correlações entre CSI e rótulos pseudo-visuais de objeto
e parede, usando magnitudes CSI, RSSI, canal e noise floor; não é uma detecção
física garantida. A avaliação separa sessões e reporta accuracy e balanced
accuracy para reduzir a chance de uma classe majoritária esconder falhas. Grave
cada classe e condição em sessões diferentes antes de interpretar as métricas.
Modelos locais do formato anterior continuam carregáveis, mas não usam canal nem
noise floor até serem retreinados.

Esses rótulos são pseudo-rótulos visuais, não ground truth; os resultados
dependem da qualidade da segmentação e da diversidade das capturas. Poucos
dados ou classes ausentes fazem o treino parar com uma mensagem explicativa.

## Limites e próximos passos

- O modelo CSI local é treinado a partir das próprias capturas; sem dados reais
  diversos e sincronizados, não há pesos pré-treinados nem previsões confiáveis.
- A pose CSI de uma pessoa é experimental. Um único ESP32 não determina
  com confiabilidade posição 3D, número de pessoas ou de que lado da parede
  ocorreu o movimento. Valide cada instalação com referência visual.
- Wi-Fi e Bluetooth compartilham o rádio 2,4 GHz do ESP32. O firmware registra
  canal e noise floor dos pacotes CSI recebidos, em vez de varrer outras redes
  durante a captura. BLE não é ativado junto do CSI porque a coexistência por
  divisão de tempo pode interromper os dois fluxos; qualquer modo BLE futuro
  precisa ser medido separadamente e não deve identificar dispositivos.
- O ESP32 clássico é o coletor CSI deste protótipo. A ferramenta CSI clássica
  para Intel usa a placa 5300 e drivers Linux modificados; o AC 9462 não é
  usado aqui.
- O SegFormer B0 classifica pixels, não instâncias: objetos da mesma classe que
  se tocam podem virar uma única região, e objetos desconhecidos podem não ser
  reconhecidos.
- Treinar/avaliar o modelo Wi-Fi com capturas rotuladas e consentidas.
- Avaliar privacidade, consentimento e limites de uso dos dados coletados.

## Licença e modelos de terceiros

O código original deste projeto está sob Apache-2.0; consulte [LICENSE](./LICENSE)
e [NOTICE](./NOTICE).
Os pesos do SegFormer são baixados separadamente e não são redistribuídos aqui.
O modelo publicado em `nvidia/segformer-b0-finetuned-ade-512-512` aponta para a
NVIDIA Source Code License, que limita o uso do modelo a pesquisa/avaliação não
comercial; leia a [licença original](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)
antes de usá-lo. Os modelos e bibliotecas MediaPipe também permanecem sujeitos
às respectivas licenças de terceiros. A licença Apache-2.0 deste repositório
não substitui nem amplia essas licenças. Este aviso é informativo, não
aconselhamento jurídico.

## Uso responsável

Leia [docs/responsible-use.md](./docs/responsible-use.md) antes de coletar
imagens ou sinais de outras pessoas. O programa não envia quadros de câmera a
serviços de inferência; o primeiro uso baixa modelos dos fornecedores indicados.
Capturas, configurações locais do ESP-IDF e credenciais não devem ser publicadas.

## Referências técnicas

As novas rotinas de associação, filtro, projeção e visualização usam código
próprio. As referências orientaram as decisões de projeto. As métricas e os
pesos de outros projetos não se aplicam automaticamente a este sistema.

- [RuView](https://github.com/ruvnet/RuView) — separação dos sinais,
  sobreposição de poses e visualização espacial.
- [Norfair](https://github.com/tryolabs/norfair) — associação de detecções
  a partir da distância entre pontos corporais.
- [One Euro Filter](https://github.com/casiez/OneEuroFilter) — suavização
  adaptativa pela velocidade do movimento.
- [OpenCV](https://github.com/opencv/opencv/blob/4.x/doc/tutorials/features2d/homography/homography.markdown)
  — transformação de perspectiva para quatro cantos.

- [Espressif ESP-CSI](https://github.com/espressif/esp-csi) — exemplos oficiais
  de captura, análise e detecção experimental de presença/movimento (Apache-2.0).
- [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)
  — landmarks corporais 2D/3D estimados de imagens.
- [Coexistência RF do ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-guides/coexist.html)
  — Wi-Fi e BLE compartilham o rádio e podem competir por janelas de recepção.

## Contribuições

Discussões, issues e contribuições são bem-vindas. Antes de enviar dados,
confirme que a coleta foi feita com consentimento e não inclua capturas que
identifiquem pessoas.
