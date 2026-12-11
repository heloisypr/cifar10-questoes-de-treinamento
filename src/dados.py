"""
dados.py — Carregamento do CIFAR-10.

O CIFAR-10 tem 60.000 imagens coloridas de 32x32 pixels em 10 classes
(avião, carro, pássaro, gato, cervo, cachorro, sapo, cavalo, navio, caminhão):
50.000 para treino e 10.000 para teste.

Decisões tomadas aqui (e o porquê de cada uma):

1. TRÊS conjuntos, não dois.
   Separamos 5.000 imagens do treino para VALIDAÇÃO. Toda escolha de
   hiperparâmetro (learning rate, otimizador, regularização...) é feita olhando
   a validação. O conjunto de TESTE só é usado uma vez, no fim, para medir o
   modelo escolhido. Se escolhêssemos hiperparâmetros olhando o teste, a
   acurácia de teste deixaria de ser uma estimativa honesta.

2. Normalização por canal.
   Subtraímos a média e dividimos pelo desvio padrão de cada canal (R, G, B),
   calculados SÓ no conjunto de treino. Entradas com média ~0 e variância ~1
   deixam a superfície de erro mais "redonda", o que facilita a descida do
   gradiente.

3. Tudo na memória da placa de vídeo.
   O CIFAR-10 inteiro ocupa ~600 MB em float32. Guardar os tensores direto na
   GPU elimina o custo de copiar cada lote da CPU para a GPU e deixa cada época
   durar poucos segundos, o que permite rodar dezenas de experimentos.
"""

from dataclasses import dataclass

import torch
import torchvision

NOMES_DAS_CLASSES = [
    "avião", "carro", "pássaro", "gato", "cervo",
    "cachorro", "sapo", "cavalo", "navio", "caminhão",
]


@dataclass
class Dados:
    """Os três conjuntos, já normalizados e no dispositivo (GPU ou CPU)."""

    x_treino: torch.Tensor  # (45000, 3, 32, 32)
    y_treino: torch.Tensor  # (45000,)
    x_val: torch.Tensor     # (5000, 3, 32, 32)
    y_val: torch.Tensor     # (5000,)
    x_teste: torch.Tensor   # (10000, 3, 32, 32)
    y_teste: torch.Tensor   # (10000,)


def _para_tensor(conjunto) -> tuple[torch.Tensor, torch.Tensor]:
    """Converte o dataset do torchvision em tensores (N, 3, 32, 32) com valores em [0, 1]."""
    # conjunto.data é um array uint8 de formato (N, 32, 32, 3): altura, largura, canal.
    # O PyTorch espera (N, canal, altura, largura), por isso o permute.
    x = torch.from_numpy(conjunto.data).permute(0, 3, 1, 2).float() / 255.0
    y = torch.tensor(conjunto.targets, dtype=torch.long)
    return x, y


def carregar_cifar10(pasta: str, dispositivo: torch.device, tamanho_validacao: int = 5000) -> Dados:
    """Baixa (na primeira vez) e prepara o CIFAR-10.

    Args:
        pasta: onde guardar os arquivos baixados (~170 MB).
        dispositivo: torch.device("cuda") ou torch.device("cpu").
        tamanho_validacao: quantas imagens do treino viram validação.
    """
    treino_completo = torchvision.datasets.CIFAR10(pasta, train=True, download=True)
    teste = torchvision.datasets.CIFAR10(pasta, train=False, download=True)

    x, y = _para_tensor(treino_completo)
    x_teste, y_teste = _para_tensor(teste)

    # Divisão treino/validação com semente FIXA: todos os experimentos usam
    # exatamente a mesma divisão, senão as comparações não seriam justas.
    gerador = torch.Generator().manual_seed(1234)
    ordem = torch.randperm(len(x), generator=gerador)
    idx_val, idx_treino = ordem[:tamanho_validacao], ordem[tamanho_validacao:]
    x_treino, y_treino = x[idx_treino], y[idx_treino]
    x_val, y_val = x[idx_val], y[idx_val]

    # Média e desvio por canal, calculados apenas no treino.
    media = x_treino.mean(dim=(0, 2, 3), keepdim=True)
    desvio = x_treino.std(dim=(0, 2, 3), keepdim=True)

    def normalizar(t: torch.Tensor) -> torch.Tensor:
        return ((t - media) / desvio).to(dispositivo)

    return Dados(
        x_treino=normalizar(x_treino), y_treino=y_treino.to(dispositivo),
        x_val=normalizar(x_val), y_val=y_val.to(dispositivo),
        x_teste=normalizar(x_teste), y_teste=y_teste.to(dispositivo),
    )


def aumentar_lote(x: torch.Tensor, gerador: torch.Generator) -> torch.Tensor:
    """Aumento de dados (data augmentation) feito direto na GPU.

    Para cada imagem do lote, de forma independente:
      - espelha na horizontal com probabilidade 50%;
      - desloca até 4 pixels para qualquer lado (recorte aleatório de 32x32
        dentro da imagem com borda de 4 pixels).

    A ideia: um gato espelhado ou um pouco deslocado continua sendo um gato.
    A rede nunca vê duas vezes exatamente a mesma imagem, então fica mais
    difícil decorar o treino. É uma forma de regularização.
    """
    n = x.shape[0]
    dispositivo = x.device

    # 1) Espelhamento horizontal.
    espelhar = torch.rand(n, device=dispositivo, generator=gerador) < 0.5
    x = torch.where(espelhar[:, None, None, None], x.flip(dims=(3,)), x)

    # 2) Recorte aleatório. Primeiro aumentamos a imagem para 40x40 refletindo as bordas...
    borda = 4
    x_grande = torch.nn.functional.pad(x, (borda, borda, borda, borda), mode="reflect")
    # ...depois sorteamos, para cada imagem, o canto do recorte de 32x32.
    dy = torch.randint(0, 2 * borda + 1, (n,), device=dispositivo, generator=gerador)
    dx = torch.randint(0, 2 * borda + 1, (n,), device=dispositivo, generator=gerador)
    base = torch.arange(32, device=dispositivo)
    linhas = (dy[:, None] + base)[:, :, None]    # (n, 32, 1)
    colunas = (dx[:, None] + base)[:, None, :]   # (n, 1, 32)
    imagem = torch.arange(n, device=dispositivo)[:, None, None]
    # Indexação avançada: resultado (n, 32, 32, canais) -> voltamos para (n, canais, 32, 32).
    return x_grande.permute(0, 2, 3, 1)[imagem, linhas, colunas].permute(0, 3, 1, 2)
