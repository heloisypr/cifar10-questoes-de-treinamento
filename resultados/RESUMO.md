# Resumo dos experimentos

Acurácias em %, média ± desvio padrão entre sementes. "Melhor validação" é a melhor época de cada treino.

## Etapa 1: inicialização dos pesos

| Variante | Melhor validação | Validação na última época | Treino na última época |
|---|---|---|---|
| He (Kaiming) | 76,6 ± 0,5 | 75,5 ± 0,9 | 96,6 ± 0,4 |
| **Xavier (Glorot)** | 77,2 ± 0,6 | 76,7 ± 0,3 | 97,7 ± 0,1 |
| Normal com σ = 0,01 | 10,3 ± 0,0 | 10,0 ± 0,3 | 9,8 ± 0,1 |

![Etapa 1: inicialização dos pesos](figuras/1_inicializacao.png)

## Etapa 2: learning rate (SGD com momentum 0,9)

| Variante | Melhor validação | Validação na última época | Treino na última época |
|---|---|---|---|
| lr = 0.1 (divergiu) | 40,2 ± 26,2 | 30,3 ± 17,6 | 32,1 ± 19,1 |
| lr = 0.03 | 76,8 ± 0,5 | 73,7 ± 1,1 | 92,4 ± 0,5 |
| **lr = 0.01** | 77,2 ± 0,6 | 76,7 ± 0,3 | 97,7 ± 0,1 |
| lr = 0.003 | 74,4 ± 0,3 | 73,7 ± 0,5 | 95,9 ± 0,3 |
| lr = 0.001 | 70,4 ± 0,1 | 70,1 ± 0,2 | 79,3 ± 0,3 |

![Etapa 2: learning rate (SGD com momentum 0,9)](figuras/2_learning_rate.png)

## Etapa 3: momentum (SGD)

| Variante | Melhor validação | Validação na última época | Treino na última época |
|---|---|---|---|
| sem momentum (0) | 69,2 ± 0,4 | 69,2 ± 0,4 | 77,7 ± 0,2 |
| momentum 0,5 | 72,7 ± 0,3 | 72,2 ± 0,3 | 91,1 ± 0,5 |
| momentum 0,9 | 77,2 ± 0,6 | 76,7 ± 0,3 | 97,7 ± 0,1 |
| **momentum 0,9 + Nesterov** | 77,6 ± 0,4 | 77,0 ± 1,0 | 97,8 ± 0,2 |
| momentum 0,99 | 54,6 ± 1,0 | 40,8 ± 2,0 | 41,1 ± 2,5 |

![Etapa 3: momentum (SGD)](figuras/3_momentum.png)

## Etapa 4: algoritmo de otimização

| Variante | Melhor validação | Validação na última época | Treino na última época |
|---|---|---|---|
| SGD + momentum (lr = 0.01) | 77,6 ± 0,4 | 77,0 ± 1,0 | 97,8 ± 0,2 |
| RMSProp (lr = 0.001) | 77,4 ± 0,3 | 76,2 ± 1,0 | 97,7 ± 0,0 |
| RMSProp (lr = 0.0003) | 76,8 ± 0,8 | 75,9 ± 0,6 | 98,1 ± 0,1 |
| RMSProp (lr = 0.0001) | 74,2 ± 1,0 | 73,5 ± 1,4 | 85,3 ± 0,4 |
| **Adam (lr = 0.001)** | 78,5 ± 0,1 | 76,7 ± 0,2 | 97,7 ± 0,1 |
| Adam (lr = 0.0003) | 76,7 ± 1,0 | 76,0 ± 0,7 | 98,2 ± 0,2 |
| Adam (lr = 0.0001) | 73,7 ± 0,5 | 72,8 ± 0,4 | 85,5 ± 0,2 |

![Etapa 4: algoritmo de otimização](figuras/4_otimizador.png)

## Etapa 5: escalonamento do learning rate

| Variante | Melhor validação | Validação na última época | Treino na última época |
|---|---|---|---|
| constante | 78,5 ± 0,1 | 76,7 ± 0,2 | 97,7 ± 0,1 |
| **degrau (÷10 em 50% e 75%)** | 80,5 ± 0,6 | 80,5 ± 0,6 | 100,0 ± 0,0 |
| cosseno | 80,3 ± 0,3 | 80,2 ± 0,3 | 100,0 ± 0,0 |
| aquecimento + cosseno | 80,4 ± 0,3 | 80,3 ± 0,3 | 100,0 ± 0,0 |

![Etapa 5: escalonamento do learning rate](figuras/5_escalonador.png)

## Etapa 6: regularização

| Variante | Melhor validação | Validação na última época | Treino na última época |
|---|---|---|---|
| nenhuma | 80,5 ± 0,6 | 80,5 ± 0,6 | 100,0 ± 0,0 |
| L2 (weight decay 0.05) | 81,1 ± 0,2 | 81,0 ± 0,2 | 100,0 ± 0,0 |
| dropout 0,3 | 83,6 ± 0,6 | 83,6 ± 0,7 | 92,2 ± 0,3 |
| **aumento de dados** | 85,8 ± 0,3 | 85,8 ± 0,3 | 87,7 ± 0,4 |
| L2 + dropout | 83,5 ± 0,1 | 83,4 ± 0,1 | 92,1 ± 0,3 |
| L2 + dropout + aumento de dados | 84,6 ± 0,3 | 84,5 ± 0,3 | 82,9 ± 0,6 |

![Etapa 6: regularização](figuras/6_regularizacao.png)

## Etapa 7: comparação final (40 épocas, com teste)

| Variante | Melhor validação | Validação na última época | Treino na última época | Teste |
|---|---|---|---|---|
| linha de base | 76,7 ± 0,3 | 75,6 ± 1,1 | 98,4 ± 0,2 | 75,8 ± 0,4 |
| melhor combinação da busca | 87,8 ± 0,4 | 87,6 ± 0,4 | 92,9 ± 0,3 | 87,2 ± 0,3 |
| **melhor + todas as regularizações** | 88,2 ± 0,2 | 88,2 ± 0,2 | 88,0 ± 0,4 | 87,3 ± 0,2 |

![Etapa 7: comparação final (40 épocas, com teste)](figuras/7_final.png)
