# O que faz uma rede neural treinar bem?

**Seis questões de treinamento, medidas uma a uma no CIFAR-10.**
Trabalho final da disciplina *Introdução às Redes Neurais Artificiais* (2026/2) — Heloisy Rodrigues.

A mesma rede convolucional pequena é treinada 84 vezes. Em cada etapa muda-se **uma única decisão de treinamento** (inicialização, learning rate, momentum, otimizador, escalonamento do learning rate, regularização), mede-se o efeito na validação e a vencedora segue para a etapa seguinte.

| | Acurácia de teste (média de 3 sementes) |
|---|---|
| Linha de base (He, SGD, lr 0,01, momentum 0,9, sem escalonamento, sem regularização) | 75,8% ± 0,4 |
| **Melhor combinação** (Xavier, Adam, lr 0,001, degrau, L2 + dropout + aumento de dados) | **87,3% ± 0,2** |

São **11,6 pontos** de ganho com exatamente a mesma arquitetura: só mudaram as decisões de treinamento.

- 🎬 **Vídeo de apresentação:** _(link a preencher)_
- 📊 **Todas as tabelas e gráficos:** [resultados/RESUMO.md](resultados/RESUMO.md)

---

## Como rodar

Requisitos: Python 3.10 ou mais novo. Com placa de vídeo NVIDIA tudo leva cerca de 50 minutos (RTX 5070); em CPU funciona, mas leva muitas horas — nesse caso use o modo `--rapido`.

```bash
# 1. ambiente virtual
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)

# 2. dependências (PyTorch com CUDA: veja https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install matplotlib

# 3. ensaio de 2 minutos, para ver tudo funcionando
python src/experimentos.py --rapido

# 4. os experimentos de verdade (baixa o CIFAR-10 na primeira vez, ~170 MB)
python src/experimentos.py

# 5. gráficos e tabela-resumo
python src/graficos.py
```

Cada treino é salvo em `resultados/execucoes/`. Se o script for interrompido, basta rodar de novo: ele continua de onde parou. Os resultados mostrados neste README já estão no repositório, então o passo 5 funciona mesmo sem treinar nada.

## Organização do código

| Arquivo | O que faz |
|---|---|
| [`src/dados.py`](src/dados.py) | Baixa o CIFAR-10, separa treino / validação / teste, normaliza e implementa o aumento de dados. |
| [`src/modelo.py`](src/modelo.py) | A rede (`CNNPequena`) e as três inicializações de pesos. |
| [`src/treino.py`](src/treino.py) | A classe `Config` (todos os hiperparâmetros), otimizadores, escalonadores e o laço de treino. |
| [`src/experimentos.py`](src/experimentos.py) | As sete etapas da busca, com cache em disco. **Comece a leitura por aqui.** |
| [`src/graficos.py`](src/graficos.py) | Gera as figuras e o `RESUMO.md` a partir dos resultados salvos. |
| [`resultados/`](resultados/) | Histórico completo dos 84 treinos (JSON), figuras e tabelas. |

Todos os arquivos têm, no topo, um texto explicando o que fazem e por quê.

---

## O experimento

### Dados e modelo

- **CIFAR-10:** 60.000 imagens coloridas de 32×32 pixels em 10 classes. Um chute acerta 10%.
- **Três conjuntos:** 45.000 imagens de treino ajustam os pesos; 5.000 de **validação** servem para comparar alternativas; as 10.000 de **teste** só são usadas uma vez, na etapa final. Se o teste ajudasse a escolher alguma coisa, a nota de teste deixaria de ser uma estimativa honesta.
- **Rede:** três blocos (convolução 3×3 → ReLU → convolução 3×3 → ReLU → max-pooling) com 32, 64 e 128 filtros, depois uma camada densa de 256 neurônios e a saída de 10 classes. 814 mil parâmetros.
- **Sem Batch Normalization, de propósito.** Ela deixa a rede muito menos sensível à inicialização e ao learning rate, e esconderia justamente os efeitos que o trabalho quer medir.

### Estratégia: uma questão por vez

Testar todas as combinações seria caro demais: 3 inicializações × 5 learning rates × 5 momentums × 3 otimizadores × 4 escalonadores × 6 regularizações = 5.400 redes. Em vez disso a busca é **gulosa**: cada etapa varia uma coisa, mantém o resto fixo e passa a vencedora adiante. São 33 variantes no total.

Cada variante é treinada com **3 sementes** (pesos iniciais e ordem dos lotes diferentes). As tabelas mostram média ± desvio padrão; quando a diferença entre duas variantes é menor que o desvio, ela é tratada como empate.

A métrica de escolha é a **melhor acurácia de validação ao longo do treino** (equivale a usar parada antecipada). Cada treino das etapas 1 a 6 tem 20 épocas; a etapa final tem 40.

---

## Resultados, etapa por etapa

### 1. Inicialização dos pesos

Cada camada multiplica o sinal pelos seus pesos. Se os pesos forem pequenos demais, o sinal (e o gradiente, na volta) encolhe a cada camada até sumir. Medindo o desvio padrão das ativações numa rede recém-criada: com **He** o sinal chega à saída do mesmo tamanho que entrou; com **Xavier** chega 25 vezes menor; com uma **normal de σ = 0,01** chega milhões de vezes menor.

| Inicialização | Melhor validação (%) |
|---|---|
| He (Kaiming) | 76,6 ± 0,5 |
| **Xavier (Glorot)** | 77,2 ± 0,6 |
| Normal com σ = 0,01 | 10,3 ± 0,0 (não aprende) |

![Etapa 1](resultados/figuras/1_inicializacao.png)

**Leitura:** He e Xavier empatam (a diferença é menor que o desvio entre sementes). Numa rede de 8 camadas, basta a inicialização manter o sinal vivo. Com pesos pequenos demais a rede fica presa nos 10% do chute.

### 2. Learning rate

O learning rate é o tamanho do passo na direção contrária ao gradiente: `peso ← peso − lr × gradiente`.

| Learning rate (SGD, momentum 0,9) | Melhor validação (%) |
|---|---|
| 0,1 | 40,2 ± 26,2 (divergiu) |
| 0,03 | 76,8 ± 0,5 |
| **0,01** | 77,2 ± 0,6 |
| 0,003 | 74,4 ± 0,3 |
| 0,001 | 70,4 ± 0,1 |

![Etapa 2](resultados/figuras/2_learning_rate.png)

**Leitura:** é o hiperparâmetro mais sensível do trabalho. Dez vezes maior que o ideal, o treino diverge; dez vezes menor, perde sete pontos porque não chega ao fim da descida em 20 épocas.

### 3. Momentum

Com momentum o SGD acumula uma "velocidade" (média móvel dos gradientes): oscilações se cancelam e o movimento consistente se soma.

| Momentum (lr 0,01) | Melhor validação (%) |
|---|---|
| 0 | 69,2 ± 0,4 |
| 0,5 | 72,7 ± 0,3 |
| 0,9 | 77,2 ± 0,6 |
| **0,9 + Nesterov** | 77,6 ± 0,4 |
| 0,99 | 54,6 ± 1,0 (instável) |

![Etapa 3](resultados/figuras/3_momentum.png)

**Leitura:** mais momentum treina mais rápido, até a inércia passar do alvo (0,99). Nesterov empata com o momentum clássico. **Cuidado ao interpretar:** o passo efetivo do SGD com momentum é aproximadamente `lr / (1 − momentum)`; como o learning rate foi escolhido na etapa 2 já com momentum 0,9, momentum menor aqui também significa passos menores.

### 4. Algoritmo de otimização

- **SGD + momentum:** um único tamanho de passo para todos os pesos.
- **RMSProp:** divide o passo de cada peso pela raiz da média móvel do quadrado dos seus gradientes (um learning rate por parâmetro).
- **Adam:** momentum + escala por parâmetro.

Como RMSProp e Adam normalizam o gradiente, a escala de learning rate deles é outra; por isso cada um foi testado com três valores.

| Otimizador | Melhor validação (%) |
|---|---|
| SGD + Nesterov (lr 0,01) | 77,6 ± 0,4 |
| RMSProp (lr 0,001) | 77,4 ± 0,3 |
| RMSProp (lr 0,0003) | 76,8 ± 0,8 |
| RMSProp (lr 0,0001) | 74,2 ± 1,0 |
| **Adam (lr 0,001)** | 78,5 ± 0,1 |
| Adam (lr 0,0003) | 76,7 ± 1,0 |
| Adam (lr 0,0001) | 73,7 ± 0,5 |

![Etapa 4](resultados/figuras/4_otimizador.png)

**Leitura:** bem ajustados, os três ficam a um ponto um do outro, com o Adam na frente e mais estável entre sementes. O mesmo otimizador com o learning rate errado perde de três a cinco pontos: ajustar a taxa importa mais do que trocar de algoritmo.

### 5. Escalonamento do learning rate

Passos grandes no começo para avançar rápido, pequenos no fim para o ajuste fino.

| Escalonador (Adam, lr inicial 0,001) | Melhor validação (%) |
|---|---|
| constante | 78,5 ± 0,1 |
| **degrau** (÷10 em 50% e em 75% do treino) | 80,5 ± 0,6 |
| cosseno | 80,3 ± 0,3 |
| aquecimento + cosseno | 80,4 ± 0,3 |

![Etapa 5](resultados/figuras/5_escalonador.png)

**Leitura:** reduzir o learning rate no fim do treino vale dois pontos. Qual curva de decaimento usar quase não importa: as três empatam.

### 6. Regularização

Sem regularização a rede acerta 100% do treino e 80% da validação: ela decorou os exemplos (sobreajuste).

- **L2 / weight decay:** penaliza pesos grandes. Com Adam usamos a versão desacoplada (AdamW), com coeficiente 0,05.
- **Dropout (0,3):** desliga neurônios ao acaso em cada passo.
- **Aumento de dados:** espelhamento horizontal e deslocamento de até 4 pixels.

| Regularização | Melhor validação (%) | Treino na última época (%) |
|---|---|---|
| nenhuma | 80,5 ± 0,6 | 100,0 |
| L2 | 81,1 ± 0,2 | 100,0 |
| dropout 0,3 | 83,6 ± 0,6 | 92,2 |
| **aumento de dados** | 85,8 ± 0,3 | 87,7 |
| L2 + dropout | 83,5 ± 0,1 | 92,1 |
| L2 + dropout + aumento de dados | 84,6 ± 0,3 | 82,9 |

![Etapa 6](resultados/figuras/6_regularizacao.png)

**Leitura:** o aumento de dados é o maior ganho individual do trabalho (mais de cinco pontos). Juntar as três técnicas ficou um ponto abaixo — mas repare na acurácia de treino de 82,9%: com só 20 épocas, tanta regularização deixa a rede sem tempo de aprender. Por isso essa combinação volta na etapa final.

### 7. Comparação final, com o conjunto de teste

40 épocas, 3 sementes. O teste é medido com os pesos da melhor época de validação.

| Configuração | Melhor validação (%) | Treino final (%) | **Teste (%)** |
|---|---|---|---|
| linha de base | 76,7 ± 0,3 | 98,4 | 75,8 ± 0,4 |
| melhor combinação da busca (só aumento de dados) | 87,8 ± 0,4 | 92,9 | 87,2 ± 0,3 |
| **melhor + todas as regularizações** | 88,2 ± 0,2 | 88,0 | **87,3 ± 0,2** |

![Etapa 7](resultados/figuras/7_final.png)

**Leitura:** as duas melhores empatam no teste. Com mais épocas a regularização completa recuperou o terreno e termina sem sobreajuste (88% no treino e 88% na validação).

---

## Conclusão

**Melhor combinação encontrada:** inicialização Xavier · Adam (AdamW) com learning rate 0,001 · escalonamento em degrau · L2 (0,05) + dropout (0,3) + aumento de dados → **87,3% no teste**, contra 75,8% da linha de base.

Três lições:

1. **O learning rate foi o ajuste mais sensível.** Errar a ordem de grandeza não tem conserto: ou diverge, ou não chega.
2. **Sem regularização esta rede decora o treino.** O maior salto veio de combater o sobreajuste, principalmente com aumento de dados.
3. **Nenhum ajuste, sozinho, explica o resultado.** Inicialização, momentum e otimizador renderam um ponto ou menos cada; a soma das decisões rendeu onze.

### Limites deste trabalho

- **Busca gulosa não enxerga interações.** O melhor learning rate para o SGD não é o melhor para o Adam (por isso a etapa 4 testa três taxas por otimizador), e a ordem das etapas influencia o caminho.
- **Poucas épocas e rede pequena.** Comparações com 20 épocas favorecem o que treina rápido; a etapa 6 mostrou isso.
- **Três sementes** dão uma noção do ruído, mas diferenças menores que um ponto não devem ser lidas como efeito real.
- **Sem Batch Normalization.** Com ela, os efeitos da inicialização e do learning rate seriam bem menores.

---

## Referências

- Goodfellow, Bengio e Courville. *Deep Learning*. MIT Press, 2016. Capítulos 7 (regularização) e 8 (otimização).
- He et al. *Delving Deep into Rectifiers*. ICCV 2015. (inicialização de He)
- Glorot e Bengio. *Understanding the difficulty of training deep feedforward neural networks*. AISTATS 2010. (inicialização de Xavier)
- Kingma e Ba. *Adam: A Method for Stochastic Optimization*. ICLR 2015.
- Loshchilov e Hutter. *Decoupled Weight Decay Regularization*. ICLR 2019. (AdamW)
- Loshchilov e Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR 2017. (decaimento em cosseno)
- Srivastava et al. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 2014.
- Krizhevsky. *Learning Multiple Layers of Features from Tiny Images*. 2009. (CIFAR-10)
