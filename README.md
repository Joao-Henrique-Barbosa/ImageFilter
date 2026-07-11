# Filtragem de imagens com convolução e DFT

Este projeto aplica filtros simples a imagens em tons de cinza para mostrar,
na prática, duas formas clássicas de processamento digital de sinais:

- filtragem espacial, feita diretamente sobre os pixels por convolução 2D;
- filtragem no domínio da frequência, feita multiplicando a DFT da imagem por
  uma máscara ideal.

A ideia é que uma pessoa abrindo o projeto consiga rodar tudo sem preparar uma
imagem antes. Quando nenhuma entrada é informada, o programa gera uma imagem de
teste de `512x512` pixels com regiões suaves, bordas, padrões finos, xadrez e
texturas. Esses elementos deixam bem visível o que cada filtro preserva ou
remove.

## Como rodar

No PowerShell, dentro da pasta `Image`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Ao final, o terminal mostra o caminho do relatório PDF gerado.

Para usar uma imagem própria:

```powershell
python main.py --input caminho\para\sua_imagem.png
```

A imagem pode ser colorida ou monocromática. O programa converte para tons de
cinza automaticamente, mas exige pelo menos `512x512` pixels.

## Saídas geradas

Os arquivos ficam em `output/`:

```text
output/images/
  imagens processadas, espectros, máscaras da DFT e painéis explicativos

output/pdf/
  relatório PDF com o resumo visual do processamento

output/relatorio_trabalho_9_2.txt
  índice textual simples dos arquivos criados
```

O arquivo mais útil para uma primeira leitura é:

```text
output/pdf/relatorio_trabalho_9_2_filtragem_imagens.pdf
```

Para comparar rapidamente os resultados, abra também:

```text
output/images/results_9_2_mosaic.png
```

## Como interpretar os resultados

Os filtros passa-baixas suavizam a imagem. Eles reduzem variações rápidas, como
bordas finas e padrões alternados, e mantêm melhor as regiões de baixa variação.

Os filtros passa-altas fazem o contrário: destacam transições, detalhes e
bordas. Como esse tipo de filtro pode gerar valores negativos, o projeto soma
`128` antes de salvar essas imagens. Assim, um resultado igual a zero aparece
como cinza médio; valores positivos ficam mais claros e negativos ficam mais
escuros.

Nos filtros feitos pela DFT, o relatório mostra três coisas importantes:

- a DFT original da imagem, em escala `log(1 + |X|)`;
- a máscara `H(k1,k2)` usada como filtro;
- a DFT depois da multiplicação `Y(k1,k2) = X(k1,k2) H(k1,k2)`.

Essa visualização ajuda a ligar a ideia teórica de passa-baixas e passa-altas
ao efeito visto nos pixels.

## Estrutura do projeto

```text
main.py
  Entrada de linha de comando. Lê os argumentos e chama o processamento.

image_filtering/core.py
  Núcleo do projeto: leitura de imagem, convolução 2D, máscaras de DFT,
  geração das figuras e montagem do relatório PDF.

tests/test_image_filtering.py
  Testes das propriedades matemáticas principais, como soma dos kernels e
  remoção de imagem constante por passa-altas.
```

## Testes

Com o ambiente virtual ativado:

```powershell
python -m unittest discover -s tests -v
```
