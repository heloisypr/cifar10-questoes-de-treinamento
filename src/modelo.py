"""
modelo.py — A rede neural e as formas de inicializar seus pesos.

A rede é uma CNN pequena no estilo VGG: três blocos de
(convolução 3x3 -> ReLU -> convolução 3x3 -> ReLU -> max-pooling 2x2),
seguidos de duas camadas totalmente conectadas.

    entrada 3x32x32
      bloco 1:  32 filtros -> 32x16x16
      bloco 2:  64 filtros -> 64x8x8
      bloco 3: 128 filtros -> 128x4x4
      achatar -> 2048 valores
      densa 256 + ReLU
      densa 10 (um valor por classe; a softmax fica dentro da função de perda)

São cerca de 815 mil parâmetros.

De propósito NÃO usamos Batch Normalization. Ela deixa a rede muito menos
sensível à inicialização e ao learning rate, o que é ótimo na prática, mas
esconderia justamente os efeitos que este trabalho quer mostrar.
"""

import torch
from torch import nn

INICIALIZACOES = ("he", "xavier", "normal_pequena")


class CNNPequena(nn.Module):
    """CNN de 6 camadas convolucionais + 2 densas para imagens 3x32x32."""

    def __init__(self, dropout: float = 0.0, num_classes: int = 10):
        """
        Args:
            dropout: probabilidade de desligar cada neurônio nas camadas densas
                (0.0 = sem dropout). Depois de cada bloco convolucional usamos
                metade desse valor, porque camadas convolucionais têm poucos
                parâmetros e sofrem menos de sobreajuste.
        """
        super().__init__()

        def bloco(entrada: int, saida: int) -> list[nn.Module]:
            return [
                nn.Conv2d(entrada, saida, kernel_size=3, padding=1), nn.ReLU(),
                nn.Conv2d(saida, saida, kernel_size=3, padding=1), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(dropout / 2),
            ]

        self.extrator = nn.Sequential(*bloco(3, 32), *bloco(32, 64), *bloco(64, 128))
        self.classificador = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classificador(self.extrator(x))


def inicializar_pesos(modelo: nn.Module, metodo: str) -> None:
    """Sorteia os pesos iniciais de todas as camadas conv/densas. Vieses começam em zero.

    Por que isso importa: cada camada multiplica o sinal pelos seus pesos. Se os
    pesos forem pequenos demais, o sinal (e o gradiente, na volta) encolhe a
    cada camada até sumir; se forem grandes demais, explode. A inicialização
    escolhe a variância dos pesos para manter o sinal na mesma escala ao
    atravessar a rede.

    Métodos (n_ent = nº de entradas do neurônio, n_sai = nº de saídas):

    - "he" (Kaiming):  variância = 2 / n_ent.
        Feita para ReLU: como a ReLU zera metade dos valores, o fator 2 compensa.
    - "xavier" (Glorot): variância = 2 / (n_ent + n_sai).
        Feita para tanh/sigmoide. Com ReLU o sinal encolhe um pouco a cada camada.
    - "normal_pequena": desvio padrão fixo de 0,01 em todas as camadas.
        Era comum antes de 2010. Não leva em conta o tamanho da camada; em redes
        com várias camadas o sinal praticamente desaparece.
    """
    if metodo not in INICIALIZACOES:
        raise ValueError(f"Inicialização desconhecida: {metodo}. Opções: {INICIALIZACOES}")

    for camada in modelo.modules():
        if isinstance(camada, (nn.Conv2d, nn.Linear)):
            if metodo == "he":
                nn.init.kaiming_normal_(camada.weight, nonlinearity="relu")
            elif metodo == "xavier":
                nn.init.xavier_normal_(camada.weight)
            else:
                nn.init.normal_(camada.weight, mean=0.0, std=0.01)
            nn.init.zeros_(camada.bias)
