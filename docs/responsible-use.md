# Uso responsável

Este projeto é um protótipo de pesquisa, não um sistema de vigilância ou um
produto de segurança. Seus resultados não foram validados para decisões
operacionais, médicas, legais, de emprego, acesso ou proteção física.

## Limites técnicos

- CSI de um ESP32 pode apoiar experimentos de presença e movimento no ambiente
  calibrado, mas não identifica de forma confiável pessoas ou objetos atrás de
  paredes nem informa uma posição 3D. Uma pose inferida pelo modelo CSI
  é uma hipótese aprendida, sujeita a erros mesmo após a validação local.
- Pontos e esqueletos das câmeras são estimativas visuais 2D de pessoas visíveis à câmera.
  Podem falhar por oclusão, iluminação, enquadramento, diversidade corporal ou
  movimento; não identificam a pessoa.
- Rótulos de treino derivados da segmentação visual são pseudo-rótulos. Métricas
  de avaliação não demonstram generalização para outros cômodos, dispositivos
  ou pessoas.
- O scan de redes Wi-Fi e BLE não é executado junto à captura CSI. O firmware
  registra metadados dos pacotes recebidos; Wi-Fi e Bluetooth dividem o rádio do
  ESP32 e a coexistência pode interromper a coleta.

## Consentimento e privacidade

- Informe as pessoas no ambiente e obtenha consentimento explícito antes de
  gravar imagens ou coletar sinais que possam revelar presença e movimento.
- Não use o projeto para monitoramento oculto, rastreamento, identificação,
  inferência de atributos pessoais ou coleta de dispositivos de terceiros.
- Minimize o que grava, limite o acesso e defina um prazo de retenção. Apague as
  capturas locais quando não forem mais necessárias.
- Vídeos, CSI, rótulos e modelos treinados podem revelar informação sobre o
  ambiente. Mantenha-os fora do Git e de serviços públicos, a menos que todas as
  pessoas afetadas tenham autorizado a publicação.
- O firmware não grava SSID ou endereço MAC de terceiros. Isso não elimina a
  necessidade de consentimento, nem garante anonimato dos sinais.

## Uso e licenças de terceiros

Use os dados e o software de acordo com as leis locais, com as licenças dos
modelos baixados e com o consentimento obtido. O código do projeto usa
Apache-2.0, mas o modelo SegFormer padrão tem uma licença NVIDIA separada com
restrição não comercial; consulte a seção de licença do README e a licença
original antes de qualquer redistribuição ou uso comercial.

Se uma previsão puder afetar a segurança, os direitos ou o bem-estar de alguém,
não a use como única evidência nem como substituto de avaliação humana
qualificada.
