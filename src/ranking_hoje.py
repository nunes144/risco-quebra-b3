"""Fase 7: o resultado final. O modelo retreinado com todos os anos e o ranking de risco de hoje.

O teste (Fases 5 e 6) já cumpriu o papel de medir a qualidade: a média dos dois modelos teve AUC de 0,90 e
avisou 18 das 23 crises de 2020 em diante. Agora os dois modelos são treinados de novo com TODAS as fotos que
já têm resposta completa (2011 até um ano antes dos dados), para aprenderem também com as crises recentes
(Light, Americanas, Casas Bahia...). Os ajustes continuam os mesmos das Fases 5 e 6; nada é escolhido aqui.

O ranking usa a foto mais recente (o último fim de trimestre) e mostra, para cada empresa:
  - posição: pela média das posições dos dois modelos (a melhor ordenação no teste);
  - probabilidade de crise em 12 meses: pela regressão logística (a mais bem calibrada no teste);
  - o que pesou: as 3 variáveis que mais somam risco, na média dos dois modelos, comparando cada uma com o
    valor típico (mediana do treino). Os pontos são pontos percentuais de risco;
  - a posição no trimestre anterior, para ver quem está piorando.

Ficam fora do ranking as empresas que já estão em crise hoje (não faz sentido prever o que já aconteceu):
  - situação de crise no cadastro atual da CVM (recuperação, falência, liquidação) ou registro cancelado;
  - episódio de crise ainda aberto: começou e teve documento nos últimos 18 meses (a regra da Fase 2).
As crises que começaram DEPOIS da foto (entre o fim do trimestre e a data dos dados) são mostradas à parte,
com a posição que tinham: é um teste de verdade, porque o modelo não sabia delas.

Saídas: tabela ranking_hoje em data/risco.duckdb e outputs/ranking_hoje.csv (abre direto no Excel).

Uso (de dentro da pasta risco-quebra-b3, depois das Fases 5 e 6):
    python src/ranking_hoje.py
"""
import re

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from modelo_arvores import ARVORES, VARIAVEIS
from modelo_logistico import LISTA_DO_ANALISTA, Preparo

BANCO = "data/risco.duckdb"
CSV = "outputs/ranking_hoje.csv"
SILENCIO = pd.DateOffset(months=18)  # sem documento por 18 meses = episódio encerrado (Fase 2)
SITUACAO_DE_CRISE = r"(recupera|falen|falid|liquida)"
MOSTRAR = 30


def treinar(treino):
    """Os dois modelos das Fases 5 e 6, com os mesmos ajustes, treinados nas fotos dadas."""
    y = treino["quebra_12m"]
    preparo = Preparo().ajustar(treino)
    logistica = LogisticRegression(max_iter=2000).fit(preparo.aplicar(treino), y)
    arvores = HistGradientBoostingClassifier(**ARVORES).fit(treino[VARIAVEIS], y)
    return {"logistica": lambda d: logistica.predict_proba(preparo.aplicar(d))[:, 1],
            "arvores": lambda d: arvores.predict_proba(d[VARIAVEIS])[:, 1]}


def pontuar(fotos, modelos):
    """Risco de cada modelo, média das posições (0 = menor risco, 1 = maior) e posição no ranking."""
    f = fotos.copy()
    for nome, prever in modelos.items():
        f[nome] = prever(f)
    f["media_posicoes"] = sum(f[m].rank(pct=True) for m in modelos) / len(modelos)
    f["posicao"] = f["media_posicoes"].rank(ascending=False, method="first").astype(int)
    return f


def o_que_pesou(fotos, modelos, medianas, n=3):
    """As n variáveis que mais somam risco a cada empresa (média dos dois modelos), em texto."""
    efeitos = pd.DataFrame(0.0, index=fotos.index, columns=VARIAVEIS)
    for prever in modelos.values():
        base = prever(fotos)
        for v in VARIAVEIS:
            tipica = fotos.copy()
            tipica[v] = medianas[v]
            efeitos[v] += (base - prever(tipica)) / len(modelos)
    textos = []
    for i, linha in efeitos.iterrows():
        maiores = linha[linha > 0.0005].sort_values(ascending=False).head(n)
        textos.append([f"{v} = {fotos.at[i, v]:.2f} ({100 * e:+.1f} pts)" for v, e in maiores.items()]
                      + [""] * (n - len(maiores)))
    return pd.DataFrame(textos, index=fotos.index, columns=[f"motivo_{k + 1}" for k in range(n)])


def em_crise_hoje(banco, chaves, data_foto, data_dados):
    """Motivo para cada empresa que já está em crise na data dos dados (vazio = pode entrar no ranking)."""
    motivo = pd.Series("", index=chaves.index)
    cadastro = banco.sql("SELECT cnpj, situacao, cancelado_em FROM cadastro").df().set_index("cnpj")
    for i, chave in chaves.items():
        if chave in cadastro.index:
            situacao, cancelado = cadastro.at[chave, "situacao"], cadastro.at[chave, "cancelado_em"]
            if pd.notna(cancelado):
                motivo[i] = "registro cancelado"
            elif pd.notna(situacao) and re.search(SITUACAO_DE_CRISE, situacao.lower()):
                motivo[i] = f"cadastro: {situacao.lower()}"
    quebras = banco.sql("SELECT cnpj, inicio, ultimo_documento, tipo FROM quebras").df()
    for col in ["inicio", "ultimo_documento"]:
        quebras[col] = pd.to_datetime(quebras[col])
    abertas = quebras[(quebras["inicio"] <= data_dados) & (quebras["ultimo_documento"] + SILENCIO >= data_dados)]
    for ep in abertas.itertuples():
        for i in chaves.index[chaves == ep.cnpj]:
            if ep.inicio > data_foto:
                motivo[i] = f"crise começou depois da foto: {ep.tipo} em {ep.inicio.date()}"
            elif not motivo[i]:
                motivo[i] = f"crise em andamento: {ep.tipo} desde {ep.inicio.date()}"
    return motivo


def main():
    banco = duckdb.connect(BANCO)
    tudo = banco.sql("SELECT * FROM exemplos WHERE fora IS NULL").df()
    tudo["data"] = pd.to_datetime(tudo["data"])
    tudo["chave"] = tudo["cnpj"].str.replace(r"[^0-9]", "", regex=True)
    data_dados = pd.Timestamp(banco.sql("SELECT MAX(try_cast(Data_Entrega AS DATE)) FROM ipe").fetchall()[0][0])
    treino = tudo[tudo["resposta_completa"]]
    modelos = treinar(treino)
    medianas = treino[VARIAVEIS].median()

    crises = treino[treino["quebra_12m"] == 1]
    n_crises = (crises["chave"] + (crises["data"] + pd.to_timedelta(crises["dias_ate_quebra"], unit="D"))
                .dt.strftime("%Y-%m")).nunique()
    print(f"Modelo final: {len(treino)} fotos de {treino['data'].min().date()} a {treino['data'].max().date()}, "
          f"{int(treino['quebra_12m'].sum())} com quebra ({n_crises} crises). Dados até {data_dados.date()}.")

    datas = sorted(tudo["data"].unique())
    data_foto, data_anterior = pd.Timestamp(datas[-1]), pd.Timestamp(datas[-2])
    hoje = pontuar(tudo[tudo["data"] == data_foto], modelos)
    hoje = hoje.join(o_que_pesou(hoje, modelos, medianas))
    hoje["situacao"] = em_crise_hoje(banco, hoje["chave"], data_foto, data_dados)

    print(f"\n=== 1. Foto de {data_foto.date()}: {len(hoje)} empresas; fora do ranking por já estarem em crise ===")
    fora = hoje[hoje["situacao"] != ""]
    for linha in fora.sort_values("situacao").itertuples():
        print(f"  {linha.empresa[:40]:40s} {linha.situacao}")
    if fora.empty:
        print("  nenhuma")

    print(f"\n=== 2. Teste de verdade: crises que começaram depois de {data_foto.date()} "
          f"(posição que tinham entre {len(hoje)}) ===")
    depois = hoje[hoje["situacao"].str.startswith("crise começou depois")]
    for linha in depois.itertuples():
        print(f"  {linha.empresa[:40]:40s} posição {linha.posicao:4d}, probabilidade {100 * linha.logistica:5.1f}%"
              f"  | {linha.motivo_1}")
    if depois.empty:
        print("  nenhuma até a data dos dados")

    ranking = hoje[hoje["situacao"] == ""].drop(columns="posicao")  # riscos já calculados; só reordena
    ranking["posicao"] = ranking["media_posicoes"].rank(ascending=False, method="first").astype(int)
    anterior = pontuar(tudo[tudo["data"] == data_anterior], modelos).set_index("chave")["posicao"]
    ranking["posicao_anterior"] = ranking["chave"].map(anterior).astype("Int64")
    ranking["lista_do_analista"] = ranking["posicao"] <= np.ceil(LISTA_DO_ANALISTA * len(ranking))
    ranking = ranking.sort_values("posicao")

    print(f"\n=== 3. Ranking de risco em {data_foto.date()}: as {MOSTRAR} primeiras de {len(ranking)} "
          f"(lista do analista = {int(ranking['lista_do_analista'].sum())} primeiras) ===")
    for linha in ranking.head(MOSTRAR).itertuples():
        antes = "  nova" if pd.isna(linha.posicao_anterior) else f"{linha.posicao_anterior:6d}"
        print(f"  {linha.posicao:3d} (antes {antes}) {linha.empresa[:34]:34s} {100 * linha.logistica:5.1f}%  "
              f"{linha.motivo_1}; {linha.motivo_2}; {linha.motivo_3}")

    print("\n=== 4. Quantas empresas em cada faixa de probabilidade (regressão logística) ===")
    faixas = pd.cut(ranking["logistica"], [0, 0.01, 0.02, 0.05, 0.10, 0.20, 1.0],
                    labels=["até 1%", "1-2%", "2-5%", "5-10%", "10-20%", "acima de 20%"])
    print(ranking.groupby(faixas, observed=False).size().to_string())
    print(f"  soma das probabilidades = {ranking['logistica'].sum():.1f} crises esperadas em 12 meses "
          f"entre {len(ranking)} empresas")

    saida = ranking.rename(columns={"logistica": "probabilidade_12m", "arvores": "risco_arvores"})
    saida["data_foto"] = saida["data"].dt.date
    colunas = (["posicao", "posicao_anterior", "empresa", "cnpj", "data_foto", "probabilidade_12m",
                "risco_arvores", "media_posicoes", "lista_do_analista", "motivo_1", "motivo_2", "motivo_3"]
               + VARIAVEIS)
    banco.register("ranking_df", saida[colunas])
    banco.execute("CREATE OR REPLACE TABLE ranking_hoje AS SELECT * FROM ranking_df")
    banco.close()
    saida[colunas].round(4).to_csv(CSV, sep=";", decimal=",", index=False, encoding="utf-8-sig")
    print(f"\nTabela ranking_hoje salva em {BANCO} e planilha em {CSV}")


if __name__ == "__main__":
    main()