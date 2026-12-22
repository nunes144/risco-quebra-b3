"""Fase 4: antes de treinar, comparar as fotos de quem quebrou com as de quem não quebrou, variável por variável.

Perguntas:
  1. Quais variáveis separam os dois grupos? Medida: a AUC de cada variável sozinha. É a chance de, sorteando
     uma foto com quebra e uma sem, a variável ordenar as duas do jeito certo. 0,5 = moeda (não separa nada);
     1,0 = separa perfeitamente. Acima de 0,7 já é uma variável forte para esse tipo de problema.
  2. Como o risco muda ao longo da variável? Taxa de quebra em cada quinto (quintil) das fotos, do menor
     valor da variável para o maior. É o que o gráfico mostra.
  3. Onde estão os extremos? Os percentis 1% e 99%: a regressão logística da Fase 5 vai "aparar" cada
     variável nesses limites (um EBIT/dívida de -14 vira o do percentil 1%), porque um valor absurdo puxaria
     a reta toda.
  4. Quais variáveis repetem a mesma informação? Pares com correlação acima de 0,7 (lucro/ativo e
     EBIT/ativo, por exemplo): na regressão, usar os dois atrapalha a leitura dos pesos.
  5. Ficar vazio é um sinal? Taxa de quebra das fotos em que a variável está vazia.

Para não "olhar o futuro" nem nas escolhas do analista, a exploração usa SÓ o período de treino (fotos até
TREINO_ATE). Os anos seguintes ficam guardados para o teste da Fase 5, como se ainda não tivessem acontecido.

Uso (de dentro da pasta risco-quebra-b3, depois da Fase 3):
    python src/explorar_exemplos.py
"""
import os

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")  # só grava o arquivo, sem abrir janela
import matplotlib.pyplot as plt  # noqa: E402

BANCO = "data/risco.duckdb"
TREINO_ATE = pd.Timestamp("2019-12-31")
GRAFICO = "outputs/fase4_taxa_de_quebra_por_quintil.png"
VARIAVEIS = ["log_ativo", "log_valor_mercado", "divida_ativo", "divida_curto_prazo_pct", "caixa_ativo",
             "patrimonio_ativo", "patrimonio_negativo", "ebit_ativo", "lucro_ativo", "receita_ativo", "margem_ebit",
             "ebit_divida", "caixa_divida_cp", "liquidez_corrente", "mercado_sobre_mercado_mais_divida",
             "giro_diario", "dias_desde_balanco", "retorno_12m", "volatilidade_12m", "queda_do_pico_12m",
             "retorno_3m", "crescimento_receita", "crescimento_divida"]
CORRELACAO_ALTA = 0.7


def separacao(x, y):
    """AUC da variável sozinha e a direção: 'maior = mais risco' ou 'maior = menos risco'."""
    ok = x.notna()
    if ok.sum() < 50 or y[ok].nunique() < 2:
        return np.nan, ""
    auc = roc_auc_score(y[ok], x[ok])
    return max(auc, 1 - auc), ("maior = mais risco" if auc >= 0.5 else "maior = menos risco")


def taxa_por_quintil(x, y):
    """Taxa de quebra (%) em cada quinto das fotos, do menor valor da variável ao maior."""
    ok = x.notna()
    if ok.sum() < 50 or x[ok].nunique() <= 2:  # vazia ou sim/não: quintil não faz sentido
        return pd.Series(np.nan, index=[1, 2, 3, 4, 5])
    grupos = pd.qcut(x[ok].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    return (100 * y[ok].groupby(grupos, observed=True).mean()).round(2)


def main():
    banco = duckdb.connect(BANCO, read_only=True)
    tudo = banco.sql("SELECT * FROM exemplos WHERE fora IS NULL AND resposta_completa").df()
    banco.close()
    tudo["data"] = pd.to_datetime(tudo["data"])
    treino = tudo[tudo["data"] <= TREINO_ATE]
    teste = tudo[tudo["data"] > TREINO_ATE]
    y = treino["quebra_12m"].astype(int)

    print("=== 1. Divisão no tempo: a exploração e o treino usam só o passado ===")
    for nome, parte in [(f"treino (até {TREINO_ATE.date()})", treino), ("teste (guardado para a Fase 5)", teste)]:
        print(f"  {nome:34s} {len(parte):6d} fotos, {int(parte['quebra_12m'].sum()):4d} com quebra "
              f"({100 * parte['quebra_12m'].mean():.2f}%), "
              f"{parte.loc[parte['quebra_12m'] == 1, 'cnpj'].nunique():3d} empresas que quebraram")

    linhas = []
    for v in VARIAVEIS:
        x = treino[v]
        auc, direcao = separacao(x, y)
        linhas.append({"variavel": v, "preenchido_pct": round(100 * x.notna().mean(), 1),
                       "mediana_sem_quebra": x[y == 0].median(), "mediana_com_quebra": x[y == 1].median(),
                       "auc": auc, "direcao": direcao, "p1": x.quantile(0.01), "p99": x.quantile(0.99)})
    resumo = pd.DataFrame(linhas).sort_values("auc", ascending=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda n: f"{n:,.3f}")
    print("\n=== 2. Cada variável sozinha, ordenada pelo poder de separar quem quebrou (AUC) ===")
    print(resumo.to_string(index=False))

    print("\n=== 3. Taxa de quebra (%) por quintil da variável (1 = 20% menores valores, 5 = 20% maiores) ===")
    print(f"     (média geral do treino: {100 * y.mean():.2f}%)")
    quintis = pd.DataFrame({v: taxa_por_quintil(treino[v], y) for v in resumo["variavel"]}).T
    quintis.columns = [f"q{c}" for c in quintis.columns]
    print(quintis.dropna(how="all").to_string(float_format=lambda n: f"{n:.2f}"))
    negativo = treino["patrimonio_negativo"] == 1
    print(f"  patrimonio_negativo (sim/não): com patrimônio negativo {100 * y[negativo].mean():.2f}% "
          f"({negativo.sum()} fotos); positivo {100 * y[~negativo].mean():.2f}%")

    print(f"\n=== 4. Pares de variáveis que repetem informação (correlação de postos acima de {CORRELACAO_ALTA}) ===")
    correlacao = treino[VARIAVEIS].corr(method="spearman")
    pares = [(a, b, correlacao.loc[a, b]) for i, a in enumerate(VARIAVEIS) for b in VARIAVEIS[i + 1:]
             if abs(correlacao.loc[a, b]) > CORRELACAO_ALTA]
    for a, b, c in sorted(pares, key=lambda p: -abs(p[2])):
        print(f"  {a:34s} {b:34s} {c:+.2f}")
    if not pares:
        print("  nenhum")

    print("\n=== 5. Ficar vazio é sinal? Taxa de quebra (%) com a variável vazia e preenchida ===")
    for v in VARIAVEIS:
        vazio = treino[v].isna()
        if vazio.sum() >= 30:
            print(f"  {v:34s} vazia: {100 * y[vazio].mean():5.2f}% ({vazio.sum():5d} fotos)   "
                  f"preenchida: {100 * y[~vazio].mean():5.2f}%")

    # Gráfico: as 9 variáveis que mais separam, taxa de quebra por quintil
    os.makedirs(os.path.dirname(GRAFICO), exist_ok=True)
    melhores = [v for v in resumo["variavel"] if quintis.loc[v].notna().any()][:9]
    figura, eixos = plt.subplots(3, 3, figsize=(13, 10), sharey=True)
    for eixo, v in zip(eixos.flat, melhores):
        taxas = quintis.loc[v]
        eixo.bar(range(1, 6), taxas.values, color="#3b6ea5")
        eixo.axhline(100 * y.mean(), color="#c0392b", linestyle="--", linewidth=1)
        auc = resumo.set_index("variavel").loc[v, "auc"]
        eixo.set_title(f"{v}\nAUC {auc:.2f}", fontsize=10)
        eixo.set_xticks(range(1, 6), ["menor", "2", "3", "4", "maior"], fontsize=8)
    for eixo in eixos[:, 0]:
        eixo.set_ylabel("% das fotos com quebra em 12 meses")
    figura.suptitle(f"Taxa de quebra por quinto de cada variável (treino até {TREINO_ATE.year}; "
                    f"linha tracejada = média)", fontsize=12)
    figura.tight_layout()
    figura.savefig(GRAFICO, dpi=110)
    print(f"\nGráfico salvo em {GRAFICO}")


if __name__ == "__main__":
    main()