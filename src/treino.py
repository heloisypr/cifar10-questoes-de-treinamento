"""
treino.py — Treina UMA rede com UMA configuração e devolve o histórico.

Tudo o que o trabalho varia está na classe Config:

    inicialização -> como os pesos começam            (modelo.py)
    otimizador    -> SGD, RMSProp ou Adam
    lr            -> learning rate (tamanho do passo)
    momentum      -> "inércia" do SGD
    escalonador   -> como o learning rate muda ao longo do treino
    regularização -> L2 (weight decay), dropout e aumento de dados

A função treinar() faz o laço clássico:

    para cada época:
        para cada lote:
            previsão -> perda -> gradiente (backpropagation) -> passo do otimizador
        mede perda e acurácia na validação
"""

import math
import time
from dataclasses import asdict, dataclass

import torch
from torch import nn

from dados import Dados, aumentar_lote
from modelo import CNNPequena, inicializar_pesos

OTIMIZADORES = ("sgd", "rmsprop", "adam")
ESCALONADORES = ("constante", "degrau", "cosseno", "aquecimento_cosseno")


@dataclass(frozen=True)
class Config:
    """Uma configuração de treinamento. Os valores padrão são a nossa LINHA DE BASE."""

    inicializacao: str = "he"          # "he", "xavier" ou "normal_pequena"
    otimizador: str = "sgd"            # "sgd", "rmsprop" ou "adam"
    lr: float = 0.01                   # learning rate inicial
    momentum: float = 0.9              # só vale para o SGD
    nesterov: bool = False             # variante de Nesterov do momentum (só SGD)
    escalonador: str = "constante"     # ver criar_escalonador()
    weight_decay: float = 0.0          # força da regularização L2 (0 = desligada)
    dropout: float = 0.0               # probabilidade de dropout (0 = desligado)
    aumento_dados: bool = False        # espelhamento + recorte aleatório
    epocas: int = 20
    tamanho_lote: int = 128
    semente: int = 0                   # controla pesos iniciais e ordem dos lotes

    def como_dict(self) -> dict:
        return asdict(self)


def criar_otimizador(parametros, config: Config) -> torch.optim.Optimizer:
    """Cria o algoritmo que atualiza os pesos a partir do gradiente.

    - SGD com momentum: acumula uma média móvel dos gradientes (a "velocidade")
      e anda nessa direção. O momentum amortece o zigue-zague e acelera em
      direções consistentes.
          v <- momentum * v + gradiente
          w <- w - lr * v

    - RMSProp: divide o passo de cada peso pela raiz da média móvel do quadrado
      dos seus gradientes. Pesos com gradiente grande dão passos menores, pesos
      com gradiente pequeno dão passos maiores: um learning rate por parâmetro.
          s <- 0,99 * s + 0,01 * gradiente²
          w <- w - lr * gradiente / (raiz(s) + eps)

    - Adam: junta as duas ideias (momentum + escala por parâmetro) e corrige o
      viés das médias no começo do treino.

    Sobre a regularização L2: no SGD e no RMSProp ela entra somando
    weight_decay * w ao gradiente. No Adam essa soma seria distorcida pela
    divisão por raiz(s), então usamos o AdamW, que aplica o decaimento direto
    nos pesos ("weight decay desacoplado").
    """
    if config.otimizador == "sgd":
        return torch.optim.SGD(parametros, lr=config.lr, momentum=config.momentum,
                               nesterov=config.nesterov, weight_decay=config.weight_decay)
    if config.otimizador == "rmsprop":
        return torch.optim.RMSprop(parametros, lr=config.lr, alpha=0.99,
                                   weight_decay=config.weight_decay)
    if config.otimizador == "adam":
        if config.weight_decay > 0:
            return torch.optim.AdamW(parametros, lr=config.lr, weight_decay=config.weight_decay)
        return torch.optim.Adam(parametros, lr=config.lr)
    raise ValueError(f"Otimizador desconhecido: {config.otimizador}. Opções: {OTIMIZADORES}")


def fator_do_escalonador(nome: str, progresso: float) -> float:
    """Por quanto multiplicar o learning rate inicial, dado o progresso do treino (0 a 1).

    - "constante": sempre 1. O learning rate nunca muda.
    - "degrau": divide por 10 na metade do treino e de novo em 75%.
        Passos grandes no começo para avançar rápido, pequenos no fim para
        ajustar fino.
    - "cosseno": desce suavemente de 1 até 0 seguindo meio período de cosseno.
    - "aquecimento_cosseno": sobe linearmente de 0,1 a 1 nos primeiros 10% do
        treino (aquecimento / warmup) e depois desce em cosseno. O aquecimento
        evita passos grandes enquanto os pesos ainda são aleatórios.
    """
    if nome == "constante":
        return 1.0
    if nome == "degrau":
        return 1.0 if progresso < 0.5 else (0.1 if progresso < 0.75 else 0.01)
    if nome == "cosseno":
        return 0.5 * (1.0 + math.cos(math.pi * progresso))
    if nome == "aquecimento_cosseno":
        aquecimento = 0.1
        if progresso < aquecimento:
            return 0.1 + 0.9 * progresso / aquecimento
        resto = (progresso - aquecimento) / (1.0 - aquecimento)
        return 0.5 * (1.0 + math.cos(math.pi * resto))
    raise ValueError(f"Escalonador desconhecido: {nome}. Opções: {ESCALONADORES}")


def criar_escalonador(otimizador, config: Config, passos_totais: int):
    """Escalonador atualizado a cada LOTE (não a cada época), para curvas suaves."""
    return torch.optim.lr_scheduler.LambdaLR(
        otimizador, lambda passo: fator_do_escalonador(config.escalonador, passo / passos_totais))


@torch.no_grad()
def avaliar(modelo: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """Devolve (perda média, acurácia) do modelo em um conjunto, sem treinar."""
    modelo.eval()  # desliga o dropout: na avaliação usamos a rede inteira
    perda_total, acertos = 0.0, 0
    for inicio in range(0, len(x), 1000):
        saida = modelo(x[inicio:inicio + 1000])
        alvo = y[inicio:inicio + 1000]
        perda_total += nn.functional.cross_entropy(saida, alvo, reduction="sum").item()
        acertos += (saida.argmax(dim=1) == alvo).sum().item()
    return perda_total / len(x), acertos / len(x)


def treinar(config: Config, dados: Dados, avaliar_no_teste: bool = False, verboso: bool = False) -> dict:
    """Treina uma rede do zero com a configuração dada.

    Args:
        config: os hiperparâmetros.
        dados: conjuntos de treino/validação/teste já no dispositivo.
        avaliar_no_teste: se True, guarda os pesos da melhor época (pela
            validação) e mede a acurácia de TESTE com eles. Só usamos isso na
            etapa final, depois de todas as escolhas feitas.
        verboso: imprime uma linha por época.

    Returns:
        dicionário com a configuração, o histórico por época e os resumos.
    """
    dispositivo = dados.x_treino.device

    # A semente fixa os pesos iniciais e a ordem dos lotes. Rodar a mesma
    # configuração com sementes diferentes mostra quanto do resultado é sorte.
    torch.manual_seed(config.semente)
    gerador = torch.Generator(device=dispositivo).manual_seed(config.semente)

    modelo = CNNPequena(dropout=config.dropout).to(dispositivo)
    inicializar_pesos(modelo, config.inicializacao)

    n = len(dados.x_treino)
    lotes_por_epoca = n // config.tamanho_lote  # o último lote incompleto é descartado
    otimizador = criar_otimizador(modelo.parameters(), config)
    escalonador = criar_escalonador(otimizador, config, config.epocas * lotes_por_epoca)

    historico = {"perda_treino": [], "acc_treino": [], "perda_val": [], "acc_val": [], "lr": []}
    melhor_acc_val, melhor_epoca, melhores_pesos = -1.0, 0, None
    divergiu = False
    inicio_relogio = time.time()

    for epoca in range(1, config.epocas + 1):
        modelo.train()  # liga o dropout
        ordem = torch.randperm(n, device=dispositivo, generator=gerador)
        soma_perda = torch.zeros((), device=dispositivo)
        soma_acertos = torch.zeros((), device=dispositivo)

        for i in range(lotes_por_epoca):
            indices = ordem[i * config.tamanho_lote:(i + 1) * config.tamanho_lote]
            x, y = dados.x_treino[indices], dados.y_treino[indices]
            if config.aumento_dados:
                x = aumentar_lote(x, gerador)

            saida = modelo(x)                                  # 1) previsão (forward)
            perda = nn.functional.cross_entropy(saida, y)      # 2) quão errada ela está
            otimizador.zero_grad(set_to_none=True)
            perda.backward()                                   # 3) gradientes (backpropagation)
            otimizador.step()                                  # 4) atualiza os pesos
            escalonador.step()                                 # 5) atualiza o learning rate

            soma_perda += perda.detach()
            soma_acertos += (saida.argmax(dim=1) == y).sum()

        perda_treino = (soma_perda / lotes_por_epoca).item()
        acc_treino = (soma_acertos / (lotes_por_epoca * config.tamanho_lote)).item()

        # Perda "não é um número": o treino divergiu (learning rate alto demais, em geral).
        if not math.isfinite(perda_treino):
            divergiu = True
            break

        perda_val, acc_val = avaliar(modelo, dados.x_val, dados.y_val)
        historico["perda_treino"].append(perda_treino)
        historico["acc_treino"].append(acc_treino)
        historico["perda_val"].append(perda_val)
        historico["acc_val"].append(acc_val)
        historico["lr"].append(otimizador.param_groups[0]["lr"])

        if acc_val > melhor_acc_val:
            melhor_acc_val, melhor_epoca = acc_val, epoca
            if avaliar_no_teste:
                melhores_pesos = {k: v.clone() for k, v in modelo.state_dict().items()}

        if verboso:
            print(f"  época {epoca:3d}  perda treino {perda_treino:.3f}  acc treino {acc_treino:.3f}"
                  f"  perda val {perda_val:.3f}  acc val {acc_val:.3f}")

    resultado = {
        "config": config.como_dict(),
        "historico": historico,
        "divergiu": divergiu,
        # "melhor" = época com maior acurácia de validação (equivale a parada antecipada).
        # Se o treino divergiu logo de início, vale o acaso: 10% em 10 classes.
        "melhor_acc_val": melhor_acc_val if melhor_acc_val >= 0 else 0.1,
        "melhor_epoca": melhor_epoca,
        "acc_val_final": historico["acc_val"][-1] if historico["acc_val"] else 0.1,
        "acc_treino_final": historico["acc_treino"][-1] if historico["acc_treino"] else 0.1,
        "segundos": round(time.time() - inicio_relogio, 1),
    }

    if avaliar_no_teste and melhores_pesos is not None:
        modelo.load_state_dict(melhores_pesos)
        _, resultado["acc_teste"] = avaliar(modelo, dados.x_teste, dados.y_teste)

    return resultado
