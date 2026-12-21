# Captura assíncrona e latência

Para priorizar a resposta dos esqueletos e do CSI ao vivo, marque **Baixa
latência** antes de iniciar no `wifisense-gui`. No terminal, use:

```bash
python -m wifisense --camera 0 --serial-port COM4 --low-latency
python -m wifisense --camera 0 --reference-camera 1 --wall-box auto --serial-port COM4 --low-latency
```

A taxa de `--output-fps` controla a reprodução do MP4. A taxa de inferência
depende das câmeras e do computador. Um stream IP com buffer no celular,
na rede ou no decodificador pode continuar atrasado. Para comparar, teste
também uma webcam USB e mantenha iluminação, resolução e fontes iguais.

## Escolher o modo

| Comportamento | Padrão | Baixa latência ao vivo |
|---|---|---|
| Pose e janela de CSI | Do quadro em processamento | Do quadro em processamento |
| Parede e objetos | Segmentação por quadro | Em segundo plano, no máximo 5 vezes por segundo |
| Entrada do SegFormer | 320×320 na CPU, tamanho do modelo na GPU | 224×224 |
| Rótulos de cena no CSV | Todos os quadros analisados | Só os quadros enviados ao SegFormer |

O modo padrão é indicado para treinar o classificador de cenas e para uma
câmera que se move. Em gravações de entrada, a segmentação é feita a
cada quadro quando habilitada.

**Só pose** (`--pose-only`) dispensa o SegFormer em vídeos e ao vivo.
Tem prioridade sobre `--low-latency` e exige área manual para projetar.
Sem segmentação, `wall_fraction` fica em branco e `points_json` contém
`[]`. Use esse modo para visualizar pose com menos processamento.
Para treinar cena ou usar parede automática, mantenha a segmentação ligada.

Em baixa latência, a vista clássica informa a idade da camada de cena. A máscara de
parede e os pontos de objetos podem ter até 350 ms. Depois disso, ou se a
resolução mudar, a camada desaparece até haver novo resultado. O programa
não reutiliza o ponto vermelho de pessoa de uma segmentação passada. O
esqueleto verde continua vindo da pose atual. Uma projeção em parede
automática depende da máscara disponível. Um retângulo manual é mais estável
com câmera fixa. Sem quadro da câmera 2 dentro da tolerância, a projeção
dessa câmera fica vazia.

Na gravação, o resultado de cada segmentação é associado apenas ao quadro
que originou o pedido. Nos demais, `wall_fraction` fica em branco e
`points_json` contém `[]`. O treino de cena ignora essas linhas. Os pontos
de pose continuam disponíveis independentemente da taxa de segmentação.
A imagem anotada do MP4 reproduz a sobreposição que estava disponível na
prévia, portanto a camada de objetos pode diferir dos rótulos exatos do CSV.

## Se a câmera cair

Uma leitura ao vivo que falha inicia até três tentativas de reabertura,
com esperas de 0,2, 0,5 e 1 segundo. O backend FFmpeg recebe limites de
3,5 s na abertura e 2,5 s na leitura de URLs. Drivers de webcam podem
ter outros tempos. Ao aguardar a principal sem quadros por um segundo,
a prévia deixa de exibir a última pose. Após reconexão, a gravação sinaliza
a lacuna. O campo `reconnections` conta retornos bem-sucedidos. Se as
tentativas se esgotarem, confira a fonte e inicie outra sessão. O fim de
um arquivo encerra a leitura sem reconexão.

## Medir no seu equipamento

Grave duas sessões ao vivo com pastas novas e a mesma configuração. Encerre
cada uma com `q` antes de iniciar a seguinte.

```bash
python -m wifisense --camera 0 --output-dir runs/padrao
python -m wifisense --camera 0 --output-dir runs/rapido --low-latency
python examples/latency.py runs/padrao runs/rapido
```

A comparação exclui os primeiros cinco quadros de cada sessão. Ajuste com
`--warmup`. O percentil 95 indica o tempo em que pelo menos 95% dos quadros
ficaram prontos. Compare também FPS e quadros pulados. Em
`observations.csv`:

- `latency_ms` mede da saída de `VideoCapture.read()` da câmera principal
  até o quadro anotado pronto para entrega. Não inclui transporte anterior
  à leitura, atualização física da tela nem gravação. Fica em branco em arquivos.
- `processing_ms` começa quando o processamento recebe o quadro da fila.
- `skipped_frames` conta os quadros da câmera principal substituídos por
  outros mais recentes antes do processamento. É acumulado por sessão.
- `segmentation_age_ms` registra a idade da camada mostrada. Zero significa
  segmentação do quadro atual e vazio significa que a camada não estava disponível.

## Integrar em um programa Python

```python
import asyncio
import threading
from wifisense.pipeline import run_camera_async


async def main():
    stop = threading.Event()
    capture = asyncio.create_task(
        run_camera_async(0, low_latency=True, stop_event=stop)
    )
    await asyncio.sleep(30)
    stop.set()
    print(await capture)


asyncio.run(main())
```

A API usa uma thread para as chamadas bloqueantes do OpenCV. A janela fica
desativada por padrão. A inicialização dos modelos também consome parte
do tempo do exemplo. Ao cancelar a tarefa, o programa solicita a parada,
finaliza a gravação pendente e aguarda a liberação dos recursos. Uma leitura
de dispositivo, um download ou uma operação de disco em andamento pode
demorar para terminar. Os callbacks `on_frame`, `on_timing`, `on_stall` e `get_view` são síncronos
na thread de captura. Mantenha-os curtos e use `loop.call_soon_threadsafe`
para comunicar resultados ao loop de eventos.

## Organização do processamento

O [servidor de sensoriamento do RuView](https://github.com/ruvnet/RuView/blob/main/v2/crates/wifi-densepose-sensing-server/src/main.rs)
serviu de referência para limitar filas, isolar tarefas bloqueantes e controlar
a idade dos dados. A implementação em Python usa um leitor por câmera ao vivo,
uma fila de prévia de um quadro, leitura serial em blocos e gravação ordenada
em uma thread separada. No máximo três quadros ficam pendentes no gravador.
Se o disco atrasar, o processamento espera espaço antes de buscar o quadro
mais recente. A segunda câmera é consultada sem bloquear a principal.
