"""
experimentos.py — Roda todos os experimentos do trabalho, do começo ao fim.

Uso:
    python src/experimentos.py            # tudo (cerca de 1 hora numa GPU recente)
    python src/experimentos.py --rapido   # ensaio de poucos minutos, só para ver funcionando

ESTRATÉGIA: busca gulosa, uma questão de treinamento por vez
----------------------------------------------------------------
Testar todas as combinações seria caro demais (3 inicializações x 5 learning
rates x 5 momentums x 3 otimizadores x 4 escalonadores x 6 regularizações =
5.400 redes). Em vez disso, andamos em ETAPAS. Cada etapa varia UMA coisa,
mantém o resto fixo e passa a vencedora para a etapa seguinte:

    1. inicialização  ->  2. learning rate  ->  3. momentum  ->  4. otimizador
    ->  5. escalonamento do learning rate  ->  6. regularização  ->  7. final

A vencedora de cada etapa é a variante com a maior acurácia de VALIDAÇÃO
(média de 3 sementes, olhando a melhor época de cada treino).

Limite dessa estratégia, para ser honesta: ela não enxerga interações. O
melhor learning rate para o SGD não é o melhor para o Adam, por exemplo. Onde
isso pesa mais (etapa 4), cada otimizador é testado com mais de um learning rate.

CACHE: cada treino é salvo em resultados/execucoes/<identificador>.json.
Se o script for interrompido, é só rodar de novo: ele continua de onde parou.
"""

import argparse
import hashlib
import json
import statistics
from dataclasses import replace
from pathlib import Path

import torch

from dados import carregar_cifar10
from treino import Config, treinar

RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / "dados"


def identificador(config: Config, avaliar_no_teste: bool) -> str:
    """Nome de arquivo único para uma configuração (hash do conteúdo)."""
    texto = json.dumps({**config.como_dict(), "teste": avaliar_no_teste}, sort_keys=True)
    return hashlib.sha1(texto.encode()).hexdigest()[:16]


class Experimentos:
    """Guarda os dados, o cache em disco e o registro das etapas."""

    def __init__(self, pasta_resultados: Path, sementes: list[int], dispositivo: torch.device):
        self.pasta_execucoes = pasta_resultados / "execucoes"
        self.pasta_execucoes.mkdir(parents=True, exist_ok=True)
        self.pasta_resultados = pasta_resultados
        self.sementes = sementes
        self.dados = carregar_cifar10(str(PASTA_DADOS), dispositivo)
        self.etapas = []  # registro de tudo, salvo em etapas.json para os gráficos

    def executar(self, config: Config, avaliar_no_teste: bool = False) -> dict:
        """Treina a configuração, ou lê do cache se ela já foi treinada."""
        arquivo = self.pasta_execucoes / f"{identificador(config, avaliar_no_teste)}.json"
        if arquivo.exists():
            return json.loads(arquivo.read_text(encoding="utf-8"))
        resultado = treinar(config, self.dados, avaliar_no_teste=avaliar_no_teste)
        arquivo.write_text(json.dumps(resultado), encoding="utf-8")
        return resultado

    def etapa(self, titulo: str, chave: str, variantes: dict[str, Config],
              avaliar_no_teste: bool = False) -> Config:
        """Roda todas as variantes de uma etapa (cada uma com todas as sementes).

        Args:
            titulo: nome legível da etapa.
            chave: nome curto, usado nos arquivos dos gráficos.
            variantes: {rótulo: configuração}.

        Returns:
            a configuração vencedora (maior média de melhor acurácia de validação).
        """
        print(f"\n=== {titulo} ===")
        linhas = []
        for rotulo, config in variantes.items():
            execucoes = [self.executar(replace(config, semente=s), avaliar_no_teste)
                         for s in self.sementes]

            def media_e_desvio(campo: str) -> tuple[float, float]:
                valores = [e[campo] for e in execucoes if campo in e]
                desvio = statistics.stdev(valores) if len(valores) > 1 else 0.0
                return statistics.mean(valores), desvio

            linha = {
                "rotulo": rotulo,
                "config": config.como_dict(),
                "ids": [identificador(replace(config, semente=s), avaliar_no_teste) for s in self.sementes],
                "divergiu": any(e["divergiu"] for e in execucoes),
                "melhor_acc_val": media_e_desvio("melhor_acc_val"),
                "acc_val_final": media_e_desvio("acc_val_final"),
                "acc_treino_final": media_e_desvio("acc_treino_final"),
                "segundos": statistics.mean(e["segundos"] for e in execucoes),
            }
            if avaliar_no_teste:
                linha["acc_teste"] = media_e_desvio("acc_teste")
            linhas.append(linha)

            m, d = linha["melhor_acc_val"]
            extra = "  [DIVERGIU]" if linha["divergiu"] else ""
            if avaliar_no_teste:
                extra += f"  teste {linha['acc_teste'][0]:.2%}"
            print(f"  {rotulo:42s} val {m:.2%} ± {d:.2%}  treino {linha['acc_treino_final'][0]:.2%}"
                  f"  ({linha['segundos']:.0f}s por treino){extra}")

        vencedora = max(linhas, key=lambda l: l["melhor_acc_val"][0])
        print(f"  -> vencedora: {vencedora['rotulo']}")
        self.etapas.append({"titulo": titulo, "chave": chave, "variantes": linhas,
                            "vencedora": vencedora["rotulo"]})
        (self.pasta_resultados / "etapas.json").write_text(
            json.dumps(self.etapas, ensure_ascii=False, indent=1), encoding="utf-8")
        return variantes[vencedora["rotulo"]]


def rodar_tudo(exp: Experimentos, epocas: int, epocas_final: int) -> None:
    """As sete etapas, em ordem. Cada uma parte da vencedora da anterior."""

    # LINHA DE BASE: uma escolha "razoável de livro-texto", sem nenhum ajuste fino.
    base = Config(epocas=epocas)

    # 1) INICIALIZAÇÃO DOS PESOS -------------------------------------------------
    melhor = exp.etapa("Etapa 1: inicialização dos pesos", "1_inicializacao", {
        "He (Kaiming)": replace(base, inicializacao="he"),
        "Xavier (Glorot)": replace(base, inicializacao="xavier"),
        "Normal com σ = 0,01": replace(base, inicializacao="normal_pequena"),
    })

    # 2) LEARNING RATE -------------------------------------------------------------
    # Escala logarítmica: o que importa é a ordem de grandeza.
    melhor = exp.etapa("Etapa 2: learning rate (SGD com momentum 0,9)", "2_learning_rate", {
        f"lr = {lr}": replace(melhor, lr=lr) for lr in (0.1, 0.03, 0.01, 0.003, 0.001)
    })

    # 3) MOMENTUM ------------------------------------------------------------------
    # Atenção ao interpretar: o learning rate foi escolhido na etapa 2 COM
    # momentum 0,9. O passo efetivo do SGD com momentum é cerca de lr / (1 - momentum),
    # então momentum menor, com o mesmo lr, também significa passos menores.
    melhor = exp.etapa("Etapa 3: momentum (SGD)", "3_momentum", {
        "sem momentum (0)": replace(melhor, momentum=0.0),
        "momentum 0,5": replace(melhor, momentum=0.5),
        "momentum 0,9": replace(melhor, momentum=0.9),
        "momentum 0,9 + Nesterov": replace(melhor, momentum=0.9, nesterov=True),
        "momentum 0,99": replace(melhor, momentum=0.99),
    })

    # 4) ALGORITMO DE OTIMIZAÇÃO ---------------------------------------------------
    # RMSProp e Adam normalizam o gradiente, então a escala de learning rate
    # deles é outra (tipicamente 100x menor que a do SGD). Por isso cada um é
    # testado com três valores.
    variantes = {f"SGD + momentum (lr = {melhor.lr})": melhor}
    for nome, otimizador in (("RMSProp", "rmsprop"), ("Adam", "adam")):
        for lr in (0.001, 0.0003, 0.0001):
            variantes[f"{nome} (lr = {lr})"] = replace(
                melhor, otimizador=otimizador, lr=lr, momentum=0.0, nesterov=False)
    melhor = exp.etapa("Etapa 4: algoritmo de otimização", "4_otimizador", variantes)

    # 5) ESCALONAMENTO DO LEARNING RATE -------------------------------------------
    melhor = exp.etapa("Etapa 5: escalonamento do learning rate", "5_escalonador", {
        "constante": replace(melhor, escalonador="constante"),
        "degrau (÷10 em 50% e 75%)": replace(melhor, escalonador="degrau"),
        "cosseno": replace(melhor, escalonador="cosseno"),
        "aquecimento + cosseno": replace(melhor, escalonador="aquecimento_cosseno"),
    })

    # 6) REGULARIZAÇÃO -------------------------------------------------------------
    # O valor de weight decay depende do otimizador: no SGD/RMSProp é a L2
    # clássica somada ao gradiente; no Adam usamos AdamW (decaimento
    # desacoplado), cuja escala usual é bem maior.
    wd = 0.05 if melhor.otimizador == "adam" else 5e-4
    sem_reg = replace(melhor, weight_decay=0.0, dropout=0.0, aumento_dados=False)
    tudo = replace(sem_reg, weight_decay=wd, dropout=0.3, aumento_dados=True)
    melhor = exp.etapa("Etapa 6: regularização", "6_regularizacao", {
        "nenhuma": sem_reg,
        f"L2 (weight decay {wd})": replace(sem_reg, weight_decay=wd),
        "dropout 0,3": replace(sem_reg, dropout=0.3),
        "aumento de dados": replace(sem_reg, aumento_dados=True),
        "L2 + dropout": replace(sem_reg, weight_decay=wd, dropout=0.3),
        "L2 + dropout + aumento de dados": tudo,
    })

    # 7) FINAL: mais épocas e, só agora, o conjunto de TESTE ----------------------
    # Regularização forte precisa de mais épocas para render; por isso a
    # combinação com todas as regularizações entra de novo aqui, mesmo que não
    # tenha vencido a etapa 6 com poucas épocas.
    finais = {
        "linha de base": replace(base, epocas=epocas_final),
        "melhor combinação da busca": replace(melhor, epocas=epocas_final),
    }
    if melhor != tudo:
        finais["melhor + todas as regularizações"] = replace(tudo, epocas=epocas_final)
    exp.etapa(f"Etapa 7: comparação final ({epocas_final} épocas, com teste)", "7_final",
              finais, avaliar_no_teste=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Roda os experimentos de treinamento no CIFAR-10.")
    parser.add_argument("--rapido", action="store_true",
                        help="ensaio: 1 semente e poucas épocas, salvo em resultados_rapido/")
    args = parser.parse_args()

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", torch.cuda.get_device_name(0) if dispositivo.type == "cuda" else "CPU")
    # Deixa o cuDNN escolher a convolução mais rápida para o nosso tamanho de lote.
    torch.backends.cudnn.benchmark = True

    if args.rapido:
        exp = Experimentos(RAIZ / "resultados_rapido", sementes=[0], dispositivo=dispositivo)
        rodar_tudo(exp, epocas=2, epocas_final=3)
    else:
        exp = Experimentos(RAIZ / "resultados", sementes=[0, 1, 2], dispositivo=dispositivo)
        rodar_tudo(exp, epocas=20, epocas_final=40)
    print("\nPronto. Gere os gráficos com: python src/graficos.py")


if __name__ == "__main__":
    main()
