# Movimento por zona e oscilações lentas

Essas ferramentas funcionam localmente. Use os sensores em um ambiente
controlado com autorização de quem estiver nele. Os arquivos podem revelar
horários e padrões de atividade. Mantenha-os fora do Git.

## Usar vários ESP32 no mesmo computador

Conecte uma placa por porta serial. Feche outros programas que estejam usando
essas portas. Em cada posição, verifique que o rádio recebe pacotes do enlace
de interesse e evite movimentação durante a calibração inicial. A configuração
abaixo grava 60 segundos na pasta indicada, que precisa ser nova.

```bash
wifisense-zones --port sala=COM4 --port cozinha=COM5 --seconds 60 --output-dir runs/casa
```

No Linux, use por exemplo `--port sala=/dev/ttyUSB0`. A taxa serial é comum
a todas as portas e pode ser alterada com `--baudrate`. Sem `--seconds`,
use Ctrl+C para encerrar. O programa cria uma pasta datada em `runs/` se
`--output-dir` for omitido.

Cada placa tem um leitor independente e seu próprio detector de movimento.
A cada 50 ms, o programa consulta a última leitura de cada zona, registra
as mudanças em `zones.jsonl` e também as imprime. Por exemplo:

```json
{"timestamp_ns":4321000000,"state":"movimento","active":["sala"],"zones":{"sala":"movimento","cozinha":"estavel"}}
```

- `active` contém os nomes de todos os enlaces com movimento. Vários enlaces
  podem reagir à mesma pessoa. A zona é o nome dado ao sensor e não equivale
  a uma localização física comprovada.
- Se uma zona indicar movimento, o estado agregado será `movimento`. Sem
  movimento, o estado só será `estavel` quando todas estiverem estáveis.
- Uma leitura expira após 1 segundo sem dados e a zona passa a `sem_sinal`.
  Uma falha de leitura aparece como `erro`. Na ausência de movimento, uma
  zona indisponível deixa o estado geral `incompleto`. Cada placa recalibra
  após pausas longas e mudanças de canal ou de perfil.

Para repetir a análise com os dados brutos da mesma captura:

```bash
wifisense-zones --csv sala=runs/casa/csi-sala.csv --csv cozinha=runs/casa/csi-cozinha.csv
```

O replay percorre as amostras ordenadas pelo tempo e pode mostrar transições
mais curtas do que o intervalo de consulta ao vivo. Use arquivos com o mesmo
relógio monotônico de referência. O registro simultâneo acima estima o
deslocamento do relógio de cada placa na primeira amostra. Não há compensação
de deriva. CSVs independentes com tempos locais de placas diferentes não
ficam sincronizados automaticamente.

## Analisar uma oscilação do sinal

Experimente com um sinal sintético de 14 ciclos/min, variação de ganho, picos
isolados e pequenas irregularidades no tempo de chegada:

```bash
python examples/rhythm_demo.py > oscilacao.csv
wifisense-motion --csv oscilacao.csv --rhythm --changes --report oscilacao.html
```

No Windows PowerShell antigo, gere o arquivo com
`python examples/rhythm_demo.py | Set-Content -Encoding ascii oscilacao.csv`.
Abra o HTML e mova o cursor para o final da sessão. O painel apresenta a
frequência, o número de subportadoras concordantes e a concentração espectral.
Para analisar uma captura da câmera, substitua o arquivo por `runs/<sessão>/csi.csv`.
Para acompanhar uma placa e gravar o sinal, use:

```bash
wifisense-motion --port COM4 --rhythm --changes --record ensaio.csv --report ensaio.html
```

O bloco `rhythm` aparece no JSON apenas com a opção `--rhythm`. Durante a
calibração ou movimento, o estimador limpa a janela. `aguardando` indica
que ainda faltam dados. `sem_pico` indica que o sinal não passou pelos
critérios. Nesses casos a frequência fica nula, e não zero.

### O que o número significa

O estimador exige 30 segundos de sinal estável após a calibração, pelo menos
quatro amplitudes e intervalos de até 400 ms. Mantém até 128 subportadoras,
normaliza o ganho e reamostra a 10 Hz. Um filtro de Hampel reduz picos
isolados. O algoritmo remove a tendência linear e aplica janela de Hann e
uma transformada rápida de Fourier. Reavalia no máximo a cada dois segundos.

A busca cobre 6 a 30 ciclos por minuto, com resolução de 2 ciclos/min.
É necessário que pelo menos três subportadoras e mais da metade das que
apresentam variação suficiente concordem com o pico, com tolerância de um
intervalo de frequência. Cada uma precisa concentrar ao menos 60% da potência
na faixa do pico e seus dois vizinhos. `concentration` é a mediana dessas
frações. Não representa probabilidade de presença.

**A frequência é uma propriedade das oscilações do CSI.** Ventiladores,
interferências, taxas de amostragem insuficientes e outros efeitos do ambiente
podem produzir padrões semelhantes. A ferramenta não mede sinais vitais
nem identifica a causa da oscilação.

## Compatibilidade com ESP-CSI

O monitor, o leitor da câmera e a captura por zonas reconhecem `CSI`, `CSI2`
e as linhas `CSI_DATA` do exemplo `csi_recv` da Espressif com 25 ou 15 campos
e pares I/Q de 8 bits com sinal. Use a velocidade do seu firmware no campo
ao lado da porta serial da interface ou por linha de comando:

```bash
python -m wifisense --camera 0 --serial-port COM4 --baudrate 115200
wifisense-motion --port COM4 --baudrate 115200 --changes
wifisense-motion --csv esp-csi.csv --report esp-csi.html
```

O padrão continua sendo 921600. Para importar um CSV da Espressif, mantenha
a linha de cabeçalho e apenas linhas de dados, sem logs de inicialização.
São necessárias as colunas `type`, `local_timestamp`, `rssi`, `noise_floor`,
`channel`, `len`, `first_word` e `data`. A lista de componentes I/Q deve estar
entre aspas. A entrada original pode conter endereços MAC. O adaptador não
os inclui nos arquivos produzidos pelo projeto. Use uma única origem por
captura. O leitor não separa emissores pelo MAC.

O adaptador verifica tamanho e valores, ignora os quatro primeiros bytes
quando sinalizados como inválidos e interpreta o contador local em
microssegundos de 32 bits, inclusive quando impresso com sinal. Formatos
LLTF empacotados ou com componentes de maior profundidade ficam fora
deste suporte.

## Referências

- [RuView](https://github.com/ruvnet/RuView) orientou o uso de zonas,
  validade temporal das leituras e análise espectral.
- [CSIKit](https://github.com/Gi-z/CSIKit) documenta filtragem por
  subportadora e o uso de Hampel no pré-processamento.
- [ESP-CSI da Espressif](https://github.com/espressif/esp-csi/tree/master/examples/get-started/csi_recv)
  define o formato de entrada do adaptador.

O código foi implementado localmente. Não é necessário instalar os três
projetos de referência.
