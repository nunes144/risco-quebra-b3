"""Fase 6: um modelo de árvores de decisão (gradient boosting), a explicação de cada previsão e as crises perdidas.

Gradient boosting: uma sequência de árvores pequenas (até 3 perguntas cada, como "a liquidez está abaixo de 0,8?"
e depois "a ação caiu mais de 50%?"). Cada árvore nova corrige o erro das anteriores; o risco final é a soma de
todas. Diferente da regressão logística, capta COMBINAÇÕES ("liquidez baixa E ação desabando") e não se importa
com extremos, vazios ou variáveis repetidas. Por isso usa as 23 variáveis da Fase 4, sem aparar nem preencher.
Para não decorar os poucos exemplos de quebra (95 no treino), as árvores são rasas, cada folha precisa de pelo
menos 40 fotos e o aprendizado é lento. Esses ajustes são fixados antes de olhar o teste e não mudam depois.

Comparação no mesmo teste da Fase 5 (2020 em diante), com as mesmas medidas, entre:
  - a regressão logística da Fase 5 (retreinada aqui, igual);
  - as árvores;
  - a média das duas (média das posições no ranking de cada trimestre).

Explicação de cada previsão ("o que pesou"): para cada variável, quanto o risco da empresa mudaria se aquela
variável fosse a de uma empresa típica (a mediana do treino). Ex.: se o risco é 12% e, com a liquidez corrente
típica, seria 5%, a liquidez está somando 7 pontos de risco. Funciona igual para qualquer modelo.

Crises perdidas: para cada crise do teste, a melhor posição que a empresa alcançou em cada ordenação nos 4
trimestres antes do pedido. Avisada = esteve entre os 10% de maior risco em pelo menos um trimestre.

Uso (de dentro da pasta risco-quebra-b3, depois da Fase 5):
    python src/modelo_arvores.py
"""
import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from modelo_logistico import LISTA_DO_ANALISTA, TREINO_ATE, Preparo, captura

BANCO = "data/risco.duckdb"
VARIAVEIS = ["log_ativo", "log_valor_mercado", "divida_ativo", "divida_curto_prazo_pct", "caixa_ativo",
             "patrimonio_ativo", "patrimonio_negativo", "ebit_ativo", "lucro_ativo", "receita_ativo", "margem_ebit",
             "ebit_divida", "caixa_divida_cp", "liquidez_corrente", "mercado_sobre_mercado_mais_divida",
             "giro_diario", "dias_desde_balanco", "retorno_12m", "volatilidade_12m", "queda_do_pico_12m",
             "retorno_3m", "crescimento_receita", "crescimento_divida"]
ARVORES = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=40, l2_regularization=1.0,
               random_state=0)
CASOS = [("LIGHT S", "2023-03-31"), ("GRUPO CASAS BAHIA", "2024-03-31"), ("AMERICANAS", "2022-12-31"),
         ("AGROGALAXY", "2024-06-30"), ("ONCOCL", "2026-06-30"), ("RA.ZEN S", "2025-12-31")]


def explicar(prever, linha, medianas, n=4):
    """Quanto cada variável soma ao risco desta foto, comparado com o valor típico (mediana do treino)."""
    risco = prever(linha)[0]
    efeitos = []
    for v in VARIAVEIS:
        tipica = linha.copy()
        tipica[v] = medianas[v]
        efeitos.append((v, linha[v].iloc[0], risco - prever(tipica)[0]))
    efeitos.sort(key=lambda e: -abs(e[2]))
    return risco, efeitos[:n]


def main():
    banco = duckdb.connect(BANCO)
    tudo = banco.sql("SELECT * FROM exemplos WHERE fora IS NULL").df()
    tudo["data"] = pd.to_datetime(tudo["data"])
    completo = tudo[tudo["resposta_completa"]]
    treino = completo[completo["data"] <= TREINO_ATE]
    teste = completo[completo["data"] > TREINO_ATE].copy()
    y_treino = treino["quebra_12m"]

    preparo = Preparo().ajustar(treino)
    logistica = LogisticRegression(C=1.0, max_iter=2000).fit(preparo.aplicar(treino), y_treino)
    arvores = HistGradientBoostingClassifier(**ARVORES).fit(treino[VARIAVEIS], y_treino)
    modelos = {
        "logística (Fase 5)": lambda d: logistica.predict_proba(preparo.aplicar(d))[:, 1],
        "árvores": lambda d: arvores.predict_proba(d[VARIAVEIS])[:, 1],
    }
    for nome, prever in modelos.items():
        teste[nome] = prever(teste)
        tudo[nome] = prever(tudo)
    for d in (teste, tudo):  # média das posições no trimestre (0 = menor risco, 1 = maior)
        d["média dos dois"] = sum(d.groupby("data")[m].rank(pct=True) for m in modelos) / 2
    sinal = 1 if roc_auc_score(y_treino, treino["queda_do_pico_12m"].fillna(0)) >= 0.5 else -1
    teste["só queda_do_pico_12m"] = sinal * teste["queda_do_pico_12m"].fillna(0)
    ordenacoes = list(modelos) + ["média dos dois", "só queda_do_pico_12m"]

    print(f"Treino: {len(treino)} fotos até {TREINO_ATE.date()} ({int(y_treino.sum())} com quebra). "
          f"Teste: {len(teste)} fotos ({int(teste['quebra_12m'].sum())} com quebra).")
    print("\n=== 1. Teste (2020 em diante): as ordenações lado a lado ===")
    linhas = []
    for nome in ordenacoes:
        por_foto, por_crise, crises = captura(teste, nome)
        linhas.append({"ordenacao": nome, "auc": roc_auc_score(teste["quebra_12m"], teste[nome]),
                       "precisao_media": average_precision_score(teste["quebra_12m"], teste[nome]),
                       "captura_fotos_top10": por_foto, "captura_crises_top10": por_crise, "crises": crises})
    print(pd.DataFrame(linhas).to_string(index=False, float_format=lambda n: f"{n:.3f}"))

    print("\n=== 2. Calibração das árvores no teste ===")
    faixas = pd.cut(teste["árvores"], [0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 1.0],
                    labels=["até 0,5%", "0,5-1%", "1-2%", "2-5%", "5-10%", "10-20%", "acima de 20%"])
    print(teste.groupby(faixas, observed=True).agg(
        fotos=("árvores", "size"), risco_medio_previsto=("árvores", "mean"),
        quebra_observada=("quebra_12m", "mean"), quebras=("quebra_12m", "sum")
    ).to_string(float_format=lambda n: f"{100 * n:.2f}%"))

    print("\n=== 3. O que as árvores mais usam (quanto a AUC do teste cai se a variável for embaralhada) ===")
    importancia = permutation_importance(arvores, teste[VARIAVEIS], teste["quebra_12m"], scoring="roc_auc",
                                         n_repeats=5, random_state=0)
    ordem = np.argsort(-importancia.importances_mean)
    for i in ordem[:12]:
        print(f"  {VARIAVEIS[i]:34s} AUC cai {importancia.importances_mean[i]:+.3f}")

    print("\n=== 4. Cada crise do teste: melhor posição nos 4 trimestres antes do pedido (* = avisada, top 10%) ===")
    quebras = teste[teste["quebra_12m"] == 1].copy()
    quebras["inicio"] = (quebras["data"] + pd.to_timedelta(quebras["dias_ate_quebra"], unit="D")).dt.strftime("%Y-%m")
    tamanho = teste.groupby("data")["cnpj"].transform("size")
    corte = np.ceil(LISTA_DO_ANALISTA * tamanho)
    for nome in ordenacoes:
        posicao = teste.groupby("data")[nome].rank(ascending=False, method="first")
        quebras[nome] = (posicao.loc[quebras.index].astype(int).astype(str)
                         + np.where(posicao.loc[quebras.index] <= corte.loc[quebras.index], "*", " "))
    melhor = quebras.groupby(["empresa", "inicio"])[ordenacoes].agg(
        lambda s: min(s, key=lambda p: int(p.rstrip("* "))))
    melhor.index = [f"{e[:28]} ({i})" for e, i in melhor.index]
    print(melhor.sort_index().to_string())
    print(f"  (lista dos 10% = umas {int(corte.median())} empresas por trimestre)")

    print("\n=== 5. O que pesou: explicação das árvores para casos reais (pontos de risco somados por variável) ===")
    medianas = treino[VARIAVEIS].median()
    prever = modelos["árvores"]
    for padrao, dia in CASOS:
        linha = tudo[tudo["empresa"].str.upper().str.contains(padrao) & (tudo["data"] == pd.Timestamp(dia))]
        if linha.empty:
            continue
        linha = linha.iloc[[0]]
        risco, efeitos = explicar(prever, linha, medianas)
        print(f"\n  {linha['empresa'].iloc[0][:40]} em {dia}: risco {100 * risco:.1f}% "
              f"(logística: {100 * linha['logística (Fase 5)'].iloc[0]:.1f}%)")
        for v, valor, efeito in efeitos:
            print(f"    {v:34s} = {valor:9.3f} (típico {medianas[v]:8.3f})  {100 * efeito:+6.1f} pontos")

    tudo["posicao_arvores"] = tudo.groupby("data")["árvores"].rank(ascending=False, method="first")
    banco.register("previsoes_df", tudo[["cnpj", "empresa", "data", "árvores", "logística (Fase 5)",
                                         "média dos dois", "posicao_arvores", "quebra_12m", "dias_ate_quebra",
                                         "resposta_completa"]].rename(columns={
        "árvores": "risco_arvores", "logística (Fase 5)": "risco_logistica", "média dos dois": "media_posicoes"}))
    banco.execute("CREATE OR REPLACE TABLE previsoes_arvores AS SELECT * FROM previsoes_df")
    banco.close()
    print(f"\nTabela previsoes_arvores salva em {BANCO}")


if __name__ == "__main__":
    main()