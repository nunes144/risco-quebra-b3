"""Fase 5: o primeiro modelo. Regressão logística treinada no passado (fotos até 2019) e testada em anos que
ela nunca viu (2020 em diante).

Como a regressão logística funciona: cada variável recebe um peso; o modelo soma variável x peso e transforma a
soma numa probabilidade entre 0% e 100% (pela curva logística). Peso positivo = quanto maior a variável, mais
risco. É o modelo clássico de risco de crédito, e é transparente: dá para ler cada peso e explicar cada previsão.

Preparação (todos os números calculados SÓ no treino e depois aplicados ao teste, para não olhar o futuro):
  1. aparar cada variável nos percentis 1% e 99% do treino (um EBIT/dívida de -14 vira o do percentil 1%);
  2. preencher vazios. Dois vazios têm significado (Fase 4): sem dívida de curto prazo -> caixa/dívida CP fica
     no teto (folga máxima) e % da dívida no curto prazo = 0. Os outros vazios recebem a mediana do treino e
     uma marca "estava vazio" (sem preço suficiente no ano é um sinal fraco de risco);
  3. padronizar (cada variável vira "quantos desvios-padrão acima ou abaixo da média do treino"), para que os
     pesos fiquem comparáveis entre si.

Avaliação no teste:
  - AUC: chance de o modelo ordenar certo uma foto com quebra e uma sem (0,5 = moeda; 1,0 = perfeito);
  - captura: a cada trimestre, o analista olha os 10% de empresas com maior risco. Que parte das quebras estava
    nessa lista? Contada por foto e por crise (uma crise conta como avisada se a empresa entrou na lista em
    algum dos 4 trimestres antes do pedido);
  - calibração: quando o modelo diz 5%, quebram mesmo uns 5%?
  - comparação com regras simples de uma variável só. O modelo só vale a pena se for melhor que elas.

Uso (de dentro da pasta risco-quebra-b3, depois das Fases 3 e 4):
    python src/modelo_logistico.py
"""
import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

BANCO = "data/risco.duckdb"
TREINO_ATE = pd.Timestamp("2019-12-31")
LISTA_DO_ANALISTA = 0.10  # a cada trimestre, os 10% de empresas com maior risco
VARIAVEIS = ["lucro_ativo", "volatilidade_12m", "queda_do_pico_12m", "mercado_sobre_mercado_mais_divida",
             "patrimonio_ativo", "patrimonio_negativo", "caixa_divida_cp", "liquidez_corrente",
             "divida_curto_prazo_pct", "crescimento_receita", "log_valor_mercado"]
REGRAS_SIMPLES = ["lucro_ativo", "queda_do_pico_12m", "patrimonio_ativo", "patrimonio_negativo",
                  "mercado_sobre_mercado_mais_divida"]
CASOS = "^(AMERICANAS|LIGHT S|OI S|GRUPO CASAS BAHIA|ETERNIT|PDG REALTY|SARAIVA|RENOVA|AGROGALAXY|ONCOCL|RA.ZEN S)"


class Preparo:
    """Aparar, preencher e padronizar, com números aprendidos só no treino."""

    def ajustar(self, x):
        self.limites = {v: (x[v].quantile(0.01), x[v].quantile(0.99)) for v in VARIAVEIS}
        aparado = self._aparar(x)
        self.medianas = aparado.median().fillna(0)
        self.vazias = [v for v in VARIAVEIS if x[v].isna().mean() > 0.01 and v not in self._vazio_com_sentido()]
        pronto = self._preencher(aparado, x)
        self.media, self.desvio = pronto.mean(), pronto.std().replace(0, 1).fillna(1)
        return self

    def _vazio_com_sentido(self):
        return {"caixa_divida_cp": self.limites["caixa_divida_cp"][1], "divida_curto_prazo_pct": 0.0}

    def _aparar(self, x):
        return pd.DataFrame({v: x[v].clip(*self.limites[v]) for v in VARIAVEIS}, index=x.index)

    def _preencher(self, aparado, original):
        pronto = aparado.copy()
        for v, valor in self._vazio_com_sentido().items():
            pronto[v] = pronto[v].fillna(valor)
        for v in self.vazias:
            pronto[f"{v}_vazio"] = original[v].isna().astype(float)
        # volatilidade, queda e retorno ficam vazios juntos (falta de preço): uma marca só basta
        pronto = pronto.drop(columns=[c for c in ["volatilidade_12m_vazio"] if c in pronto], errors="ignore")
        return pronto.fillna(self.medianas).fillna(0)

    def aplicar(self, x):
        pronto = self._preencher(self._aparar(x), x)
        return (pronto - self.media) / self.desvio


def captura(dados, coluna):
    """Parte das quebras que estava na lista dos 10% de maior risco do trimestre (por foto e por crise)."""
    d = dados.copy()
    d["posicao"] = d.groupby("data")[coluna].rank(ascending=False, method="first")
    d["na_lista"] = d["posicao"] <= np.ceil(LISTA_DO_ANALISTA * d.groupby("data")[coluna].transform("size"))
    quebras = d[d["quebra_12m"] == 1].copy()
    quebras["crise"] = quebras["cnpj"] + " " + (quebras["data"] + pd.to_timedelta(quebras["dias_ate_quebra"],
                                                                                    unit="D")).dt.strftime("%Y-%m")
    por_crise = quebras.groupby("crise")["na_lista"].any()
    return quebras["na_lista"].mean(), por_crise.mean(), por_crise.size


def main():
    banco = duckdb.connect(BANCO)
    tudo = banco.sql("SELECT * FROM exemplos WHERE fora IS NULL").df()
    tudo["data"] = pd.to_datetime(tudo["data"])
    completo = tudo[tudo["resposta_completa"]]
    treino = completo[completo["data"] <= TREINO_ATE]
    teste = completo[completo["data"] > TREINO_ATE].copy()

    preparo = Preparo().ajustar(treino)
    x_treino = preparo.aplicar(treino)
    modelo = LogisticRegression(C=1.0, max_iter=2000).fit(x_treino, treino["quebra_12m"])
    teste["risco"] = modelo.predict_proba(preparo.aplicar(teste))[:, 1]

    print(f"Treino: {len(treino)} fotos até {TREINO_ATE.date()}, {int(treino['quebra_12m'].sum())} com quebra. "
          f"Teste: {len(teste)} fotos de {teste['data'].min().date()} a {teste['data'].max().date()}, "
          f"{int(teste['quebra_12m'].sum())} com quebra.")

    print("\n=== 1. Pesos do modelo (variáveis padronizadas: efeito de 1 desvio-padrão a mais) ===")
    pesos = pd.DataFrame({"variavel": x_treino.columns, "peso": modelo.coef_[0]})
    pesos["chance_multiplica_por"] = [f"x {c:.2f}" for c in np.exp(pesos["peso"])]
    pesos["leitura"] = np.where(pesos["peso"] > 0, "maior = mais risco", "maior = menos risco")
    print(pesos.reindex(pesos["peso"].abs().sort_values(ascending=False).index).to_string(
        index=False, float_format=lambda n: f"{n:+.3f}"))

    print("\n=== 2. Teste (2020 em diante): modelo contra regras de uma variável só ===")
    linhas = []
    candidatos = {"modelo (regressão logística)": teste["risco"]}
    for v in REGRAS_SIMPLES:
        sinal = 1 if roc_auc_score(treino["quebra_12m"], treino[v].fillna(treino[v].median())) >= 0.5 else -1
        candidatos[f"só {v}"] = sinal * teste[v].fillna(treino[v].median())  # direção aprendida no treino
    for nome, nota in candidatos.items():
        avaliar = teste.assign(nota=nota.values)
        por_foto, por_crise, crises = captura(avaliar, "nota")
        linhas.append({"ordenacao": nome, "auc": roc_auc_score(avaliar["quebra_12m"], avaliar["nota"]),
                       "precisao_media": average_precision_score(avaliar["quebra_12m"], avaliar["nota"]),
                       "captura_fotos_top10": por_foto, "captura_crises_top10": por_crise, "crises": crises})
    comparacao = pd.DataFrame(linhas)
    print(comparacao.to_string(index=False, float_format=lambda n: f"{n:.3f}"))
    print(f"  (precisão média ao acaso = {teste['quebra_12m'].mean():.3f}, a taxa de quebra do teste)")

    print("\n=== 3. Calibração no teste: risco previsto contra quebra observada, por faixa de risco ===")
    faixas = pd.cut(teste["risco"], [0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 1.0],
                    labels=["até 0,5%", "0,5-1%", "1-2%", "2-5%", "5-10%", "10-20%", "acima de 20%"])
    calibracao = teste.groupby(faixas, observed=True).agg(fotos=("risco", "size"),
                                                          risco_medio_previsto=("risco", "mean"),
                                                          quebra_observada=("quebra_12m", "mean"),
                                                          quebras=("quebra_12m", "sum"))
    print(calibracao.to_string(float_format=lambda n: f"{100 * n:.2f}%" if n < 1 else f"{n:.0f}"))

    # Todas as fotos do modelo, inclusive as sem resposta completa, com o risco do modelo treinado até 2019
    tudo["risco"] = modelo.predict_proba(preparo.aplicar(tudo))[:, 1]
    tudo["posicao_no_trimestre"] = tudo.groupby("data")["risco"].rank(ascending=False, method="first")
    tudo["empresas_no_trimestre"] = tudo.groupby("data")["risco"].transform("size")
    tudo["periodo"] = np.where(tudo["data"] <= TREINO_ATE, "treino", "teste")
    banco.register("previsoes_df", tudo[["cnpj", "empresa", "data", "periodo", "risco", "posicao_no_trimestre",
                                         "empresas_no_trimestre", "quebra_12m", "dias_ate_quebra",
                                         "resposta_completa"]])
    banco.execute("CREATE OR REPLACE TABLE previsoes_logistica AS SELECT * FROM previsoes_df")

    print("\n=== 4. Casos reais: o risco que o modelo dava nos trimestres antes da crise ===")
    print("    (periodo = treino: o modelo já tinha visto essa quebra; teste: nunca tinha visto)")
    banco.sql(f"""
        SELECT left(empresa, 24) AS empresa, CAST(data AS DATE) AS data, periodo,
               round(100 * risco, 1) AS risco_pct,
               CAST(posicao_no_trimestre AS INT) || ' de ' || CAST(empresas_no_trimestre AS INT) AS posicao,
               quebra_12m AS quebra_em_12m, CAST(dias_ate_quebra AS INT) AS dias_ate_quebra
        FROM previsoes_logistica
        WHERE regexp_matches(upper(empresa), '{CASOS}')
          AND (quebra_12m = 1 OR data IN (SELECT MAX(data) FROM previsoes_logistica))
        ORDER BY empresa, data
    """).show(max_rows=80, max_width=200)
    banco.close()
    print(f"Tabela previsoes_logistica salva em {BANCO}")


if __name__ == "__main__":
    main()