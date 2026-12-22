"""Fase 3: os exemplos que o modelo vai estudar. Uma "foto" de cada empresa a cada fim de trimestre, só com
o que era público naquele dia, e a resposta: ela quebrou nos 12 meses seguintes?

As fotos (o que o modelo RECEBE) vêm do fundamentos-b3, com a mesma regra de "nada de olhar o futuro":
  - indicadores_em(data, 'normal'): o último balanço já divulgado na data, a soma dos últimos 4
    trimestres (receita, EBIT, lucro) e o valor de mercado com o preço da data;
  - preços até a data: retorno de 3 e 12 meses, volatilidade, queda desde o pico do ano;
  - ativo e passivo circulante do mesmo balanço (para a liquidez corrente);
  - a mesma foto de um ano antes (para o crescimento da receita e da dívida).
A resposta (o que o modelo APRENDE) vem da tabela quebras da Fase 2: quebra = 1 se um episódio com data
conhecida (recuperação judicial ou extrajudicial, falência ou Chapter 11) começa nos 365 dias depois da foto.

Quem fica fora da amostra:
  - bancos e outras financeiras: o balanço é de outro tipo (não há dívida no sentido usual);
  - fotos em que a empresa já está em crise (entre o início e o último documento do episódio): prever que
    quem já quebrou vai quebrar não ensina nada;
  - episódios com data de início aproximada (só achados pela categoria da CVM): a empresa fica fora desde
    um ano antes do início aproximado até o fim, porque não se sabe se a quebra caiu dentro dos 12 meses;
  - empresas com episódio de liquidação (holdings sem operação sendo encerradas pelos donos);
  - fotos com alerta no fundamentos-b3 (valor de mercado impossível: número de ações errado);
  - fotos com números impossíveis para uma empresa listada, que o alerta não pega: ativo total ou valor de
    mercado abaixo de R$ 1 milhão, ou valor de mercado mais de 20 vezes o ativo. A Fase 3 achou a Bombril
    valendo R$ 600 mil, a FASA valendo R$ 94 bilhões com ativo de R$ 4 milhões e a Pomifrutas com ativo de
    R$ 73 mil: unidade trocada (mil ou unidade) no balanço ou no número de ações do documento original.
As fotos dos últimos 12 meses (até a data mais recente dos dados) não têm resposta completa ainda:
ficam na tabela com resposta_completa = false, para o ranking de hoje, e fora do treino.

Uso (de dentro da pasta risco-quebra-b3, depois da Fase 2):
    python src/montar_exemplos.py
"""
import os

import duckdb
import numpy as np
import pandas as pd

BANCO = "data/risco.duckdb"
BANCO_FUNDAMENTOS = "../fundamentos-b3/data/fundamentos.duckdb"
SAIDA_POSITIVOS = "outputs/exemplos_quebra.csv"
PRIMEIRA_FOTO = "2011-03-31"
HORIZONTE = pd.Timedelta(days=365)
DIAS_MINIMOS_PRECO = 120  # retorno e volatilidade de 12 meses só com pelo menos 120 pregões no ano
MINIMO_REAIS = 1e6  # ativo total ou valor de mercado abaixo disso é unidade trocada, não empresa listada
VALOR_MERCADO_SOBRE_ATIVO_MAXIMO = 20

# Preços do ano anterior à foto: retornos diários da classe (ON ou PN) mais negociada da empresa.
# Dias de desdobramento ou grupamento (tabela eventos) ficam fora, porque o salto de preço não é retorno.
PRECOS = """
WITH janela AS (
    SELECT cnpj, classe, data, preco, volume FROM precos_classe
    WHERE data <= CAST($d AS DATE) AND data > CAST($d AS DATE) - INTERVAL 370 DAY
),
principal AS (
    SELECT cnpj, arg_max(classe, volume) AS classe
    FROM (SELECT cnpj, classe, SUM(volume) AS volume FROM janela GROUP BY ALL) GROUP BY cnpj
),
serie AS (
    SELECT j.cnpj, j.classe, j.data, j.preco, lag(j.preco) OVER (PARTITION BY j.cnpj ORDER BY j.data) AS anterior
    FROM janela AS j JOIN principal AS p USING (cnpj, classe)
),
diarios AS (
    SELECT s.cnpj, s.data, ln(s.preco / s.anterior) AS r
    FROM serie AS s
    LEFT JOIN eventos AS e ON e.cnpj = s.cnpj AND e.classe = s.classe AND e.data = s.data
    WHERE s.anterior > 0 AND s.preco > 0 AND e.cnpj IS NULL AND s.data > CAST($d AS DATE) - INTERVAL 365 DAY
),
acumulado AS (
    SELECT cnpj, data, r, SUM(r) OVER (PARTITION BY cnpj ORDER BY data) AS soma FROM diarios
)
SELECT cnpj,
       COUNT(*) AS pregoes_12m,
       exp(SUM(r)) - 1 AS retorno_12m,
       exp(coalesce(SUM(r) FILTER (WHERE data > CAST($d AS DATE) - INTERVAL 91 DAY), 0)) - 1 AS retorno_3m,
       stddev_samp(r) * sqrt(252) AS volatilidade_12m,
       exp(arg_max(soma, data) - greatest(MAX(soma), 0)) - 1 AS queda_do_pico_12m
FROM acumulado GROUP BY cnpj
"""

CIRCULANTES = """
SELECT tipo, cnpj, data_referencia,
       MAX(CASE WHEN demonstracao = 'BPA' AND conta = '1.01' THEN valor END) AS ativo_circulante,
       MAX(CASE WHEN demonstracao = 'BPP' AND conta = '2.01' THEN valor END) AS passivo_circulante
FROM contas
WHERE (demonstracao = 'BPA' AND conta = '1.01') OR (demonstracao = 'BPP' AND conta = '2.01')
GROUP BY ALL
"""


def fim_de_trimestre(ate):
    return list(pd.date_range(PRIMEIRA_FOTO, ate, freq="QE"))


def dividir(a, b):
    """a / b, vazio quando b é zero ou vazio (sem infinitos)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    return r.where(np.isfinite(r))


def montar_fotos(datas):
    """Lê o fundamentos-b3 (só leitura) e devolve uma linha por empresa e data, com os números brutos."""
    fundamentos = duckdb.connect(BANCO_FUNDAMENTOS, read_only=True)
    fotos = []
    for d in datas:
        dia = d.strftime("%Y-%m-%d")
        ind = fundamentos.execute(f"SELECT * FROM indicadores_em(DATE '{dia}', 'normal')").df()
        precos = fundamentos.execute(PRECOS, {"d": dia}).df()
        ind = ind.merge(precos, on="cnpj", how="left")
        ind["data"] = d
        fotos.append(ind)
        if d.month == 12:
            print(f"  {d.year}: {len(ind)} empresas com balanço e preço em {dia}")
    circulantes = fundamentos.execute(CIRCULANTES).df()
    fundamentos.close()
    fotos = pd.concat(fotos, ignore_index=True)
    fotos = fotos.merge(circulantes.rename(columns={"tipo": "tipo_balanco", "data_referencia": "data_balanco"}),
                        on=["tipo_balanco", "cnpj", "data_balanco"], how="left")
    return fotos


def calcular_variaveis(fotos):
    """As variáveis do modelo, todas em proporção (para comparar empresas de tamanhos diferentes)."""
    f = fotos
    divida = f["emprestimos_cp"].fillna(0) + f["emprestimos_lp"].fillna(0)
    f["divida_bruta"] = divida
    v = pd.DataFrame({"cnpj": f["cnpj"], "data": f["data"]})
    v["log_ativo"] = np.log(f["ativo_total"].where(f["ativo_total"] > 0))
    v["log_valor_mercado"] = np.log(f["valor_mercado"].where(f["valor_mercado"] > 0))
    v["divida_ativo"] = dividir(divida, f["ativo_total"])
    v["divida_curto_prazo_pct"] = dividir(f["emprestimos_cp"].fillna(0), divida)
    v["caixa_ativo"] = dividir(f["caixa"], f["ativo_total"])
    v["patrimonio_ativo"] = dividir(f["patrimonio_liquido"], f["ativo_total"])
    v["patrimonio_negativo"] = (f["patrimonio_liquido"] < 0).astype(float).where(f["patrimonio_liquido"].notna())
    v["ebit_ativo"] = dividir(f["ebit_12m"], f["ativo_total"])
    v["lucro_ativo"] = dividir(f["lucro_12m"], f["ativo_total"])
    v["receita_ativo"] = dividir(f["receita_12m"], f["ativo_total"])
    v["margem_ebit"] = f["margem_ebit"]
    v["ebit_divida"] = dividir(f["ebit_12m"], divida)
    v["caixa_divida_cp"] = dividir(f["caixa"], f["emprestimos_cp"])
    v["liquidez_corrente"] = dividir(f["ativo_circulante"], f["passivo_circulante"])
    v["mercado_sobre_mercado_mais_divida"] = dividir(f["valor_mercado"], f["valor_mercado"] + divida)
    v["giro_diario"] = dividir(f["volume_medio_diario"], f["valor_mercado"])
    v["dias_desde_balanco"] = (f["data"] - pd.to_datetime(f["data_balanco"])).dt.days
    poucos = f["pregoes_12m"].fillna(0) < DIAS_MINIMOS_PRECO
    for coluna in ["retorno_12m", "volatilidade_12m", "queda_do_pico_12m"]:
        v[coluna] = f[coluna].where(~poucos)
    v["retorno_3m"] = f["retorno_3m"]

    # Um ano antes: a foto do mesmo trimestre do ano anterior (se a empresa estava lá)
    um_ano = f[["cnpj", "data", "receita_12m"]].assign(divida_bruta=divida).copy()
    um_ano["data"] = um_ano["data"] + pd.offsets.QuarterEnd(4)
    um_ano = um_ano.rename(columns={"receita_12m": "receita_ano_antes", "divida_bruta": "divida_ano_antes"})
    junto = f[["cnpj", "data", "receita_12m"]].assign(divida_bruta=divida).merge(um_ano, on=["cnpj", "data"],
                                                                              how="left")
    v["crescimento_receita"] = dividir(junto["receita_12m"], junto["receita_ano_antes"].where(
        junto["receita_ano_antes"] > 0)) - 1
    v["crescimento_divida"] = dividir(junto["divida_bruta"], junto["divida_ano_antes"].where(
        junto["divida_ano_antes"] > 0)) - 1
    return v


def rotular(fotos, quebras, data_dos_dados):
    """Resposta (quebra em 12 meses) e quem fica fora da amostra, foto por foto."""
    f = fotos[["cnpj", "data"]].copy()
    f["chave"] = f["cnpj"].str.replace(r"[^0-9]", "", regex=True)
    f["quebra_12m"], f["dias_ate_quebra"], f["tipo_quebra"] = 0, np.nan, None
    f["fora"] = None
    q = quebras.copy()
    for col in ["inicio", "ultimo_documento"]:
        q[col] = pd.to_datetime(q[col])
    liquidacao = set(q.loc[q["tipo"] == "liquidacao", "cnpj"])
    por_empresa = {c: g for c, g in q[q["tipo"] != "liquidacao"].groupby("cnpj")}
    for i, (chave, d) in enumerate(zip(f["chave"], f["data"])):
        if chave in liquidacao:
            f.at[i, "fora"] = "liquidacao"
            continue
        for ep in por_empresa.get(chave, pd.DataFrame()).itertuples():
            if ep.inicio_conhecido:
                if ep.inicio <= d <= ep.ultimo_documento:
                    f.at[i, "fora"] = "ja em crise"
                elif d < ep.inicio <= d + HORIZONTE and f.at[i, "quebra_12m"] == 0:
                    f.at[i, "quebra_12m"] = 1
                    f.at[i, "dias_ate_quebra"] = (ep.inicio - d).days
                    f.at[i, "tipo_quebra"] = ep.tipo
            elif ep.inicio - HORIZONTE <= d <= ep.ultimo_documento:
                f.at[i, "fora"] = "crise com data aproximada"
    f["resposta_completa"] = f["data"] + HORIZONTE <= data_dos_dados
    return f.drop(columns="chave")


def mostrar(banco, titulo, sql, max_rows=60):
    print(f"\n=== {titulo} ===")
    banco.sql(sql).show(max_rows=max_rows, max_width=250)


def main():
    banco = duckdb.connect(BANCO)
    tabelas = [t for (t,) in banco.sql("SELECT table_name FROM information_schema.tables").fetchall()]
    if "quebras" not in tabelas:
        raise SystemExit("Rode antes: python src/montar_quebras.py")
    quebras = banco.sql("SELECT * FROM quebras").df()
    data_dos_dados = pd.Timestamp(banco.sql("SELECT MAX(try_cast(Data_Entrega AS DATE)) FROM ipe").fetchall()[0][0])
    banco.close()  # o fundamentos-b3 é aberto sozinho, só para leitura

    datas = [d for d in fim_de_trimestre(data_dos_dados) if d <= data_dos_dados]
    print(f"Montando as fotos de {len(datas)} fins de trimestre ({datas[0].date()} a {datas[-1].date()}); "
          f"dados até {data_dos_dados.date()}")
    fotos = montar_fotos(datas)
    variaveis = calcular_variaveis(fotos)
    respostas = rotular(fotos, quebras, data_dos_dados)

    tudo = pd.concat([fotos[["cnpj", "empresa", "data", "data_balanco", "divulgado_em", "plano_financeiro",
                             "alerta", "valor_mercado", "ativo_total"]].reset_index(drop=True),
                      variaveis.drop(columns=["cnpj", "data"]).reset_index(drop=True),
                      respostas.drop(columns=["cnpj", "data"]).reset_index(drop=True)], axis=1)
    tudo.loc[tudo["fora"].isna() & tudo["plano_financeiro"].fillna(False).astype(bool), "fora"] = "financeira"
    tudo.loc[tudo["fora"].isna() & tudo["alerta"].notna(), "fora"] = "alerta no fundamentos-b3"
    impossivel = ((tudo["ativo_total"] < MINIMO_REAIS) | (tudo["valor_mercado"] < MINIMO_REAIS)
                  | (tudo["valor_mercado"] > VALOR_MERCADO_SOBRE_ATIVO_MAXIMO * tudo["ativo_total"]))
    tudo.loc[tudo["fora"].isna() & impossivel, "fora"] = "numeros impossiveis"
    tudo["divulgado_em"] = pd.to_datetime(tudo["divulgado_em"])
    if (tudo["divulgado_em"] > tudo["data"]).any():
        raise SystemExit("ERRO: alguma foto usa balanço divulgado depois da data (olhou o futuro)")

    banco = duckdb.connect(BANCO)
    banco.register("tudo_df", tudo)
    banco.execute("CREATE OR REPLACE TABLE exemplos AS SELECT * FROM tudo_df ORDER BY data, cnpj")
    banco.unregister("tudo_df")

    mostrar(banco, "1. Fotos por motivo (fora = não entra no modelo)", """
        SELECT coalesce(fora, 'entra no modelo') AS situacao, COUNT(*) AS fotos, COUNT(DISTINCT cnpj) AS empresas,
               SUM(quebra_12m) AS quebra_em_12m
        FROM exemplos GROUP BY ALL ORDER BY fotos DESC
    """)
    mostrar(banco, "2. Amostra do modelo por ano: fotos, empresas e quebras nos 12 meses seguintes", """
        SELECT year(data) AS ano, COUNT(*) AS fotos, COUNT(DISTINCT cnpj) AS empresas,
               SUM(quebra_12m) AS fotos_com_quebra, COUNT(DISTINCT cnpj) FILTER (WHERE quebra_12m = 1) AS empresas_que_quebraram,
               round(100 * AVG(quebra_12m), 2) AS pct_fotos_com_quebra, bool_and(resposta_completa) AS resposta_completa
        FROM exemplos WHERE fora IS NULL GROUP BY ano ORDER BY ano
    """)
    mostrar(banco, "3. Episódios de quebra de 2011 em diante: viraram exemplo de quebra? (se não, por quê)", """
        WITH eps AS (
            SELECT cnpj, empresa, inicio FROM quebras
            WHERE inicio_conhecido AND tipo <> 'liquidacao' AND inicio >= DATE '2011-06-30'
              AND cnpj IN (SELECT cnpj FROM empresas_fundamentos)
        ),
        fotos AS (SELECT regexp_replace(cnpj, '[^0-9]', '', 'g') AS chave, data, fora, quebra_12m FROM exemplos),
        ligacao AS (
            SELECT eps.empresa, eps.inicio,
                   CASE WHEN bool_or(f.quebra_12m = 1 AND f.fora IS NULL) THEN 'sim, entra no modelo'
                        WHEN COUNT(f.data) = 0 THEN 'não: sem foto no ano anterior (sem preço ou balanço)'
                        ELSE 'não: ' || string_agg(DISTINCT coalesce(f.fora, '?'), ', ') END AS virou_exemplo
            FROM eps
            LEFT JOIN fotos AS f ON f.chave = eps.cnpj AND f.data < eps.inicio
                                 AND f.data >= eps.inicio - INTERVAL 365 DAY
            GROUP BY eps.cnpj, eps.empresa, eps.inicio
        )
        SELECT virou_exemplo, COUNT(*) AS episodios,
               array_to_string(list(left(empresa, 18) || ' ' || strftime(inicio, '%Y') ORDER BY inicio)[1:12], ' | ')
                   AS exemplos
        FROM ligacao GROUP BY virou_exemplo ORDER BY episodios DESC
    """)
    mostrar(banco, "4. Casos conhecidos: as fotos dos 4 trimestres antes da quebra", """
        SELECT left(empresa, 22) AS empresa, data, dias_ate_quebra AS dias, tipo_quebra,
               round(divida_ativo, 2) AS divida_ativo, round(patrimonio_ativo, 2) AS pl_ativo,
               round(ebit_ativo, 3) AS ebit_ativo, round(liquidez_corrente, 2) AS liq_corrente,
               round(retorno_12m, 2) AS ret_12m, round(queda_do_pico_12m, 2) AS queda_pico, fora
        FROM exemplos
        WHERE quebra_12m = 1 AND regexp_matches(upper(empresa), '^(AMERICANAS|LIGHT S|OI S|ETERNIT|PDG REALTY|GOL |AZUL|SARAIVA|RENOVA|ENEVA)')
        ORDER BY empresa, data
    """)
    mostrar(banco, "5. Variáveis: quantas fotos do modelo têm cada uma (vazio = não dá para calcular)", f"""
        UNPIVOT (SELECT {', '.join(f'round(100 * AVG(CASE WHEN {c} IS NOT NULL THEN 1 ELSE 0 END), 1) AS {c}'
                                   for c in variaveis.columns if c not in ('cnpj', 'data'))}
                 FROM exemplos WHERE fora IS NULL)
        ON COLUMNS(*) INTO NAME variavel VALUE pct_preenchido
    """)

    os.makedirs(os.path.dirname(SAIDA_POSITIVOS), exist_ok=True)
    banco.sql("SELECT * FROM exemplos WHERE quebra_12m = 1 ORDER BY empresa, data").df().to_csv(
        SAIDA_POSITIVOS, index=False, sep=";", encoding="utf-8-sig", decimal=",")
    n = banco.sql("""SELECT COUNT(*), SUM(quebra_12m), COUNT(DISTINCT cnpj) FILTER (WHERE quebra_12m = 1)
                     FROM exemplos WHERE fora IS NULL AND resposta_completa""").fetchall()[0]
    print(f"\nTabela exemplos salva em {BANCO}. Para treinar: {n[0]} fotos com resposta completa, {n[1]} com "
          f"quebra em 12 meses ({n[2]} empresas). Fotos com quebra para conferir no Excel: {SAIDA_POSITIVOS}")
    banco.close()


if __name__ == "__main__":
    main()