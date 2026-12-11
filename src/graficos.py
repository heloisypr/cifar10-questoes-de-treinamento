"""
graficos.py — Lê os resultados salvos e gera os gráficos e a tabela-resumo.

Uso:
    python src/graficos.py            # lê resultados/
    python src/graficos.py --rapido   # lê resultados_rapido/

Para cada etapa sai uma figura (resultados/figuras/<etapa>.png) com três painéis:

    1. perda de treino por época      -> a rede está aprendendo? com que velocidade?
    2. acurácia de validação por época -> ela generaliza para imagens que não viu?
    3. barras com a melhor acurácia de validação de cada variante

Linhas e barras mostram a MÉDIA das sementes; a faixa clara e a barra de erro
mostram ± 1 desvio padrão. Se duas variantes têm faixas sobrepostas, a diferença
entre elas pode ser só sorte.

Também grava resultados/RESUMO.md com todas as tabelas em Markdown.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera arquivos sem abrir janela
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent

# Paleta categórica com ordem fixa, escolhida para continuar distinguível por
# pessoas com daltonismo. A cor segue a variante (a mesma nos três painéis).
CORES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TINTA, TINTA_SUAVE, GRADE, FUNDO = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": FUNDO, "axes.facecolor": FUNDO, "savefig.facecolor": FUNDO,
    "font.size": 11, "text.color": TINTA, "axes.labelcolor": TINTA_SUAVE,
    "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE,
    "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def curvas(pasta: Path, ids: list[str], campo: str) -> tuple[np.ndarray, np.ndarray]:
    """Média e desvio (entre sementes) de uma curva do histórico, época a época.

    Treinos que divergiram param antes do fim; completamos com NaN para que as
    curvas tenham o mesmo comprimento e a linha simplesmente termine ali.
    """
    series = [json.loads((pasta / "execucoes" / f"{i}.json").read_text(encoding="utf-8"))["historico"][campo]
              for i in ids]
    comprimento = max((len(s) for s in series), default=0)
    if comprimento == 0:
        return np.array([]), np.array([])
    matriz = np.full((len(series), comprimento), np.nan)
    for linha, s in enumerate(series):
        matriz[linha, :len(s)] = s
    with np.errstate(all="ignore"):
        return np.nanmean(matriz, axis=0), np.nanstd(matriz, axis=0)


def figura_da_etapa(pasta: Path, etapa: dict) -> Path:
    """Desenha os três painéis de uma etapa e salva o PNG."""
    variantes = etapa["variantes"]
    fig, (ax_perda, ax_acc, ax_barras) = plt.subplots(
        1, 3, figsize=(16, 5.6), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.15]})

    for cor, v in zip(CORES, variantes):
        venceu = v["rotulo"] == etapa["vencedora"]
        estilo = {"color": cor, "linewidth": 2.6 if venceu else 1.8}
        for eixo, campo in ((ax_perda, "perda_treino"), (ax_acc, "acc_val")):
            media, desvio = curvas(pasta, v["ids"], campo)
            if len(media) == 0:
                continue
            epocas = np.arange(1, len(media) + 1)
            escala = 100 if campo == "acc_val" else 1
            eixo.plot(epocas, media * escala, label=v["rotulo"], **estilo)
            eixo.fill_between(epocas, (media - desvio) * escala, (media + desvio) * escala,
                              color=cor, alpha=0.15, linewidth=0)

    ax_perda.set_title("Perda de treino", loc="left", fontweight="bold")
    ax_perda.set_xlabel("época")
    ax_perda.set_yscale("log")
    for eixo in (ax_perda, ax_acc):  # épocas são inteiras: nada de "época 1,5"
        eixo.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax_acc.set_title("Acurácia de validação (%)", loc="left", fontweight="bold")
    ax_acc.set_xlabel("época")

    # Painel 3: barras horizontais, a primeira variante no topo.
    posicoes = np.arange(len(variantes))[::-1]
    medias = np.array([v["melhor_acc_val"][0] for v in variantes]) * 100
    desvios = np.array([v["melhor_acc_val"][1] for v in variantes]) * 100
    ax_barras.barh(posicoes, medias, color=CORES[:len(variantes)], height=0.62,
                   xerr=desvios if desvios.any() else None,
                   error_kw={"ecolor": TINTA_SUAVE, "capsize": 3, "linewidth": 1.2})
    for y, m, d, v in zip(posicoes, medias, desvios, variantes):
        texto = f"{m:.1f}".replace(".", ",")
        if v["divergiu"]:
            texto += "  (divergiu)"
        if "acc_teste" in v:
            texto += f"   teste {v['acc_teste'][0] * 100:.1f}".replace(".", ",")
        ax_barras.text(m + d + 1, y, texto, va="center", color=TINTA,
                       fontweight="bold" if v["rotulo"] == etapa["vencedora"] else "normal")
    ax_barras.set_yticks(posicoes, [v["rotulo"] for v in variantes])
    ax_barras.tick_params(axis="y", colors=TINTA, length=0)
    ax_barras.set_xlim(0, 135 if "acc_teste" in variantes[0] else 118)
    ax_barras.set_xticks([0, 25, 50, 75, 100])
    ax_barras.grid(axis="y", visible=False)
    ax_barras.set_title("Melhor validação (%)", loc="left", fontweight="bold")

    # Legenda única, embaixo, valendo para os dois painéis de curvas.
    alcas, rotulos = ax_acc.get_legend_handles_labels()
    fig.legend(alcas, rotulos, loc="outside lower left", ncol=min(4, len(rotulos)), frameon=False)
    fig.suptitle(f"{etapa['titulo']}  ·  vencedora: {etapa['vencedora']}",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")

    destino = pasta / "figuras" / f"{etapa['chave']}.png"
    destino.parent.mkdir(exist_ok=True)
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    return destino


def pct(par: list[float]) -> str:
    """Formata (média, desvio) como '85,3 ± 0,2'."""
    return f"{par[0] * 100:.1f} ± {par[1] * 100:.1f}".replace(".", ",")


def tabela_markdown(etapas: list[dict]) -> str:
    """Todas as etapas em tabelas Markdown, com a vencedora em negrito."""
    linhas = ["# Resumo dos experimentos", "",
              "Acurácias em %, média ± desvio padrão entre sementes. "
              "\"Melhor validação\" é a melhor época de cada treino.", ""]
    for etapa in etapas:
        com_teste = "acc_teste" in etapa["variantes"][0]
        linhas += [f"## {etapa['titulo']}", "",
                   "| Variante | Melhor validação | Validação na última época | Treino na última época |"
                   + (" Teste |" if com_teste else ""),
                   "|---|---|---|---|" + ("---|" if com_teste else "")]
        for v in etapa["variantes"]:
            nome = f"**{v['rotulo']}**" if v["rotulo"] == etapa["vencedora"] else v["rotulo"]
            if v["divergiu"]:
                nome += " (divergiu)"
            linha = f"| {nome} | {pct(v['melhor_acc_val'])} | {pct(v['acc_val_final'])} | {pct(v['acc_treino_final'])} |"
            if com_teste:
                linha += f" {pct(v['acc_teste'])} |"
            linhas.append(linha)
        linhas += ["", f"![{etapa['titulo']}](figuras/{etapa['chave']}.png)", ""]
    return "\n".join(linhas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera gráficos e tabela-resumo dos experimentos.")
    parser.add_argument("--rapido", action="store_true", help="usa a pasta resultados_rapido/")
    args = parser.parse_args()

    pasta = RAIZ / ("resultados_rapido" if args.rapido else "resultados")
    etapas = json.loads((pasta / "etapas.json").read_text(encoding="utf-8"))
    for etapa in etapas:
        print("figura:", figura_da_etapa(pasta, etapa))
    (pasta / "RESUMO.md").write_text(tabela_markdown(etapas), encoding="utf-8")
    print("tabela:", pasta / "RESUMO.md")


if __name__ == "__main__":
    main()
