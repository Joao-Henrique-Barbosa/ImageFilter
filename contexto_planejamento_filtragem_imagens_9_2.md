# Contexto e planejamento teorico - Trabalho 9.2

## Materiais consultados

- `C:\Users\joao1\Desktop\NONOSE~1\PROCES~2\DIGITA~1.PDF`
- `C:\Users\joao1\Desktop\NONO SEMESTRE\Processamento de Sinais\processamento_de_sinais_cropped.pdf`
- `C:\Users\joao1\Desktop\NONO SEMESTRE\Processamento de Sinais\trabalho.pdf`

O trabalho usa diretamente a formulação de convolução, SLIT, DFT/IDFT e
filtragem no domínio da frequência.

## Formulação usada

Para os filtros espaciais, foi usada a convolucao 2D:

```text
y[n1,n2] = soma h[m1,m2] x[n1-m1,n2-m2]
```

O filtro de medias `k x k` e:

```text
h_k[n1,n2] = 1 / k^2
```

O passa-altas correspondente segue o enunciado:

```text
h'_k[n1,n2] = delta[n1,n2] - h_k[n1,n2]
```

Como `soma h'_k = 0`, regioes constantes sao removidas. Para visualizacao,
resultados assinados sao deslocados em `+128`.

Para os filtros no domínio da DFT:

```text
X[k1,k2] = DFT2{x[n1,n2]}
Y[k1,k2] = X[k1,k2] H[k1,k2]
y[n1,n2] = IDFT2{Y[k1,k2]}
```

Nos itens 5 a 8, `H[k1,k2]` e retangular nas duas direcoes:

```text
|omega_x| <= omega_c e |omega_y| <= omega_c
```

Nos itens 9 e 10, `H[k1,k2]` depende apenas da direção horizontal:

```text
|omega_x| <= omega_c
```

Os passa-altas de DFT sao os complementos dos passa-baixas.
