"""Fase 2b: a tabela de quebras, com o início e o fim de cada episódio de crise, só com fontes oficiais.

"Quebra" neste projeto é o início de um episódio de crise grave da empresa: pedido de recuperação judicial,
recuperação extrajudicial, falência (ou liquidação) ou Chapter 11 (a recuperação judicial dos EUA).

O que as Fases 2a e 2b (primeira versão) mostraram sobre as fontes oficiais:
  - Os avisos à CVM (base IPE) têm a data exata, mas muitos só citam a recuperação de passagem
    ("relatório mensal", "aditamento ao plano"), e citam crises DE OUTRAS empresas: a Embraer fala da
    recuperação de clientes, a Vale da Samarco, a Natura do Chapter 11 da Avon. Por isso um aviso só conta
    se a própria empresa tiver uma CONFIRMAÇÃO de que passou por crise (lista abaixo).
  - A CVM tem categorias próprias para empresas em recuperação ou falência.
  - O cadastro tem a data da situação atual; o FCA nem sempre é atualizado (a Light seguiu "Fase
    Operacional" na recuperação de 2023), mas quando registra uma crise, ela existiu.
  - O mesmo CNPJ aparece em várias linhas do cadastro (140 casos), então ele é deduplicado.

Confirmação (vale saber depois: a tabela de quebras é a RESPOSTA que o modelo vai aprender, não um dado que
ele recebe; o que o modelo recebe continua só com o que era público na data):
  - a empresa entregou algum documento numa categoria própria de recuperação/falência; ou
  - o cadastro diz que ela está em recuperação, falida ou em liquidação; ou
  - algum nome dela na CVM teve "EM RECUPERAÇÃO", "FALIDA" ou "EM LIQUIDAÇÃO"; ou
  - algum FCA dela registrou recuperação, falência ou liquidação; ou
  - algum aviso forte dela fala da "recuperação judicial/extrajudicial DA COMPANHIA" (ela mesma; ex.: Invepar
    em 2025, que não mudou de nome nem entregou documentos nas categorias próprias); ou
  - está na lista CHAPTER_11_CONFIRMADOS (conferida lendo o fato relevante da própria empresa).

A regra dos episódios, empresa por empresa, em ordem de data:
  1. Um episódio começa no primeiro aviso "forte" (pedido, ajuizamento, petição inicial, deferimento,
     homologação de recuperação extrajudicial, autofalência, Chapter 11, data do cadastro) ou no primeiro
     documento numa categoria própria. Se começou só pela categoria, a data de início é aproximada
     (inicio_conhecido = false). Não contam avisos de acompanhamento: aditamento, aditivo, relatório,
     encerramento, desistência, incorporação, Chapter 15...
  2. Enquanto a empresa continua mandando documentos sobre o assunto, sem passar 18 meses calada, é o mesmo
     episódio: a Oi de 2016 a 2026 é uma crise só, mesmo com o segundo pedido em 2023.
  3. Depois de 18 meses de silêncio, só um aviso FORTE abre um episódio novo (ex.: a OSX em 2013 e de novo
     em 2024; a Casas Bahia em 2024 e em 2026). Um documento de categoria própria depois do silêncio é a
     mesma crise de antes, de uma empresa que passou um tempo sem entregar nada.

Liquidação: no cadastro, muitas "liquidações" são holdings sem operação sendo encerradas pelos donos (Parcom,
Forpart, Daleth...). Elas ficam na tabela com tipo = 'liquidacao', para a Fase 3 decidir o que fazer.

Uso (de dentro da pasta risco-quebra-b3, depois das Fases 1 e 2a):
    python src/montar_quebras.py
"""
import os

import duckdb
import pandas as pd

BANCO = "data/risco.duckdb"
BANCO_FUNDAMENTOS = "../fundamentos-b3/data/fundamentos.duckdb"
SAIDA_CSV = "outputs/quebras.csv"
SILENCIO_QUE_ENCERRA = pd.Timedelta(days=548)  # 18 meses
SITUACOES_DE_QUEBRA = {
    "EM RECUPERAÇÃO JUDICIAL OU EQUIVALENTE": "recuperacao judicial",
    "EM RECUPERAÇÃO EXTRAJUDICIAL": "recuperacao extrajudicial",
    "FALIDA": "falencia",
    "LIQUIDAÇÃO EXTRAJUDICIAL": "liquidacao",
    "EM LIQUIDAÇÃO JUDICIAL": "liquidacao",
}
CHAPTER_11_CONFIRMADOS = ["GOL LINHAS%", "AZUL S%"]
CASOS_CONHECIDOS = ["OI S%", "AMERICANAS%", "LIGHT S.A%", "GOL LINHAS%", "AZUL S%", "PDG REALTY%", "SARAIVA%",
                    "GRUPO CASAS BAHIA%", "OSX BRASIL%", "ETERNIT%", "LUPATECH%", "MMX MINERA%", "ENEVA%"]

# Todo documento da IPE sobre o assunto, já classificado. "forte" = pode marcar o início de um episódio;
# "categoria" = está numa categoria da CVM própria de empresas em recuperação ou falência.
DOCUMENTOS = """
WITH base AS (
    SELECT regexp_replace(CNPJ_Companhia, '[^0-9]', '', 'g') AS cnpj,
           try_cast(Data_Entrega AS DATE) AS data,
           regexp_replace(Assunto, '[[:space:]]+', ' ', 'g') AS assunto,
           regexp_replace(strip_accents(lower(coalesce(Assunto, ''))), '[[:space:]]+', ' ', 'g') AS a,
           strip_accents(lower(coalesce(Categoria, ''))) AS c,
           regexp_replace(strip_accents(lower(concat_ws(' ', Categoria, Tipo, Especie, Assunto))),
                          '[[:space:]]+', ' ', 'g') AS texto
    FROM ipe
),
classificados AS (
    SELECT *,
        CASE
            WHEN a LIKE '%chapter 11%' THEN 'chapter 11'
            WHEN a LIKE '%recuperacao extrajudicial%' THEN 'recuperacao extrajudicial'
            WHEN a LIKE '%recuperacao judicial%' THEN 'recuperacao judicial'
            WHEN a LIKE '%falencia%' THEN 'falencia'
            WHEN c LIKE 'informacoes de companhias em recuperacao%' THEN 'recuperacao judicial'
            WHEN c IN ('informacoes companhias em falencia', 'sentenca de falencia') THEN 'falencia'
        END AS evento,
        c LIKE 'informacoes de companhias em recuperacao%'
            OR c IN ('informacoes companhias em falencia', 'sentenca de falencia') AS categoria,
        regexp_matches(a, '(encerra|aditamento|aditivo|relatorio|esclarec|cumprimento|indeferi|saida|desisten'
                          '|incorpora|chapter 15|capitulo 15)') AS acompanhamento
    FROM base
    WHERE texto LIKE '%chapter 11%' OR texto LIKE '%recuperacao judicial%' OR texto LIKE '%recuperacao extrajudicial%'
       OR texto LIKE '%falencia%'
)
SELECT cnpj, data, evento, assunto, categoria,
       NOT acompanhamento AND (
           (evento = 'chapter 11')
           OR (evento LIKE 'recuperacao%'
               AND regexp_matches(a, '(pedido|ajuiz|deferi|requer|peticao inicial|protocolo d[ao] (pedido|peticao))'))
           OR (evento = 'recuperacao extrajudicial' AND regexp_matches(a, 'homolog'))
           OR (evento = 'falencia' AND NOT regexp_matches(a, '(subsidiari|controlad|\\bspe\\b)')
               AND (c = 'sentenca de falencia' OR regexp_matches(a, '(autofalencia|decret)')))
       ) AS forte
FROM classificados WHERE data IS NOT NULL
"""

# Empresas com alguma confirmação oficial de que passaram por crise (ver docstring)
CONFIRMADAS = """
WITH nomes AS (
    SELECT regexp_replace(CNPJ_Companhia, '[^0-9]', '', 'g') AS cnpj, Nome_Companhia AS nome FROM ipe
    UNION
    SELECT regexp_replace(CNPJ_CIA, '[^0-9]', '', 'g'), DENOM_SOCIAL FROM cadastro_cvm
),
motivos AS (
    SELECT DISTINCT cnpj, 'categoria propria' AS motivo FROM documentos_df WHERE categoria
    UNION ALL
    SELECT cnpj, 'cadastro' FROM cadastro WHERE situacao IN {situacoes}
    UNION ALL
    SELECT DISTINCT cnpj, 'nome' FROM nomes
    WHERE regexp_matches(upper(strip_accents(nome)), '(EM RECUPERA|FALID|FALENCIA|EM LIQUIDA|LIQUIDACAO)')
    UNION ALL
    SELECT DISTINCT regexp_replace(CNPJ_Companhia, '[^0-9]', '', 'g'), 'FCA' FROM fca_geral
    WHERE regexp_matches(lower(strip_accents(Situacao_Emissor)), '(recupera|falencia|liquida)')
    UNION ALL
    SELECT DISTINCT cnpj, 'aviso da propria companhia' FROM documentos_df
    WHERE forte AND regexp_matches(lower(strip_accents(assunto)), 'recuperacao (judicial|extrajudicial) da companhia')
      AND NOT regexp_matches(lower(strip_accents(assunto)), 'da companhia (controlad|investid|subsidiari|coligad)')
    UNION ALL
    SELECT DISTINCT cnpj, 'chapter 11 conferido' FROM nomes WHERE {chapter_11}
)
SELECT cnpj, string_agg(DISTINCT motivo, ', ') AS confirmacao FROM motivos GROUP BY cnpj
"""


def montar_episodios(documentos):
    """Percorre os documentos de cada empresa em ordem de data e separa os episódios pela regra do docstring."""
    episodios = []
    for cnpj, docs in documentos.sort_values(["cnpj", "data"]).groupby("cnpj", sort=False):
        atual, ja_teve_episodio = None, False
        for doc in docs.itertuples():
            if atual is not None and doc.data - atual["ultimo_documento"] >= SILENCIO_QUE_ENCERRA:
                atual = None  # 18 meses sem nenhum documento: o episódio acabou
            if atual is None:
                # A categoria própria só abre o PRIMEIRO episódio; um episódio novo exige um aviso forte
                if not (doc.forte or (doc.categoria and not ja_teve_episodio)):
                    continue  # menção solta, fora de episódio: não abre nada
                ja_teve_episodio = True
                atual = {"cnpj": cnpj, "inicio": doc.data, "tipo": doc.evento, "fonte": doc.fonte,
                         "aviso_inicial": doc.assunto, "inicio_conhecido": bool(doc.forte),
                         "ultimo_documento": doc.data, "documentos": 0, "eventos": set()}
                episodios.append(atual)
            atual["ultimo_documento"] = doc.data
            atual["documentos"] += 1
            atual["eventos"].add(doc.evento)
    tabela = pd.DataFrame(episodios)
    tabela["eventos"] = tabela["eventos"].map(lambda e: ", ".join(sorted(x for x in e if x)))
    tabela["episodio"] = tabela.groupby("cnpj").cumcount() + 1
    return tabela


def mostrar(banco, titulo, sql, max_rows=80):
    print(f"\n=== {titulo} ===")
    banco.sql(sql).show(max_rows=max_rows, max_width=250)


def main():
    banco = duckdb.connect(BANCO)
    tabelas = [t for (t,) in banco.sql("SELECT table_name FROM information_schema.tables").fetchall()]
    if not {"ipe", "cadastro_cvm", "fca_geral"} <= set(tabelas):
        raise SystemExit("Rode antes: python src/explorar_quebras.py e python src/explorar_fatos_relevantes.py")

    # Uma linha por CNPJ: o registro ativo (sem cancelamento) ou, se não houver, o mais recente
    banco.execute("""
        CREATE OR REPLACE TABLE cadastro AS
        SELECT regexp_replace(CNPJ_CIA, '[^0-9]', '', 'g') AS cnpj, DENOM_SOCIAL AS empresa, SIT_EMISSOR AS situacao,
               try_cast(DT_INI_SIT_EMISSOR AS DATE) AS situacao_desde, try_cast(DT_CANCEL AS DATE) AS cancelado_em
        FROM cadastro_cvm
        QUALIFY row_number() OVER (PARTITION BY regexp_replace(CNPJ_CIA, '[^0-9]', '', 'g')
                                   ORDER BY DT_CANCEL IS NULL DESC, try_cast(DT_CANCEL AS DATE) DESC NULLS FIRST,
                                            try_cast(DT_INI_SIT_EMISSOR AS DATE) DESC NULLS LAST) = 1
    """)

    documentos = banco.sql(DOCUMENTOS).df()
    documentos["fonte"] = "IPE"
    do_cadastro = banco.sql("SELECT cnpj, situacao, situacao_desde AS data FROM cadastro "
                            "WHERE situacao_desde IS NOT NULL").df()
    do_cadastro["evento"] = do_cadastro["situacao"].map(SITUACOES_DE_QUEBRA)
    do_cadastro = do_cadastro.dropna(subset=["evento"]).assign(
        assunto=lambda d: "cadastro: " + d["situacao"], categoria=False, forte=True, fonte="cadastro")
    documentos = pd.concat([documentos, do_cadastro.drop(columns="situacao")], ignore_index=True)
    documentos["data"] = pd.to_datetime(documentos["data"])
    banco.register("documentos_df", documentos)

    situacoes = "(" + ", ".join(f"'{s}'" for s in SITUACOES_DE_QUEBRA) + ")"
    chapter_11 = " OR ".join(f"upper(strip_accents(nome)) LIKE '{p}'" for p in CHAPTER_11_CONFIRMADOS)
    banco.execute("CREATE OR REPLACE TABLE confirmadas AS "
                  + CONFIRMADAS.format(situacoes=situacoes, chapter_11=chapter_11))
    confirmadas = set(c for (c,) in banco.sql("SELECT cnpj FROM confirmadas").fetchall())
    usados = documentos[documentos["cnpj"].isin(confirmadas)]
    print(f"Documentos sobre quebras: {len(documentos)} de {documentos['cnpj'].nunique()} empresas; "
          f"{len(usados)} de {usados['cnpj'].nunique()} empresas com confirmação oficial de crise")

    episodios = montar_episodios(usados)
    banco.register("episodios_df", episodios)
    banco.execute("""
        CREATE OR REPLACE TABLE quebras AS
        SELECT e.cnpj, coalesce(c.empresa, i.empresa) AS empresa, e.episodio, CAST(e.inicio AS DATE) AS inicio,
               e.inicio_conhecido, e.tipo, e.fonte, e.aviso_inicial,
               CAST(e.ultimo_documento AS DATE) AS ultimo_documento, e.documentos, e.eventos, k.confirmacao
        FROM episodios_df AS e
        JOIN confirmadas AS k USING (cnpj)
        LEFT JOIN cadastro AS c USING (cnpj)
        LEFT JOIN (SELECT regexp_replace(CNPJ_Companhia, '[^0-9]', '', 'g') AS cnpj,
                          arg_max(Nome_Companhia, Data_Entrega) AS empresa FROM ipe GROUP BY ALL) AS i USING (cnpj)
        ORDER BY inicio
    """)
    banco.execute(f"ATTACH '{BANCO_FUNDAMENTOS}' AS f (READ_ONLY)")
    banco.execute("""
        CREATE OR REPLACE TABLE empresas_fundamentos AS
        SELECT DISTINCT regexp_replace(cnpj, '[^0-9]', '', 'g') AS cnpj FROM f.balancos
    """)

    mostrar(banco, "1. Empresas com avisos fortes mas SEM confirmação (avisos ignorados; as 25 com mais avisos)", """
        SELECT left(coalesce(c.empresa, d.cnpj), 34) AS empresa, COUNT(*) AS avisos_fortes,
               MIN(d.data)::DATE AS primeiro, left(arg_min(d.assunto, d.data), 70) AS exemplo
        FROM documentos_df AS d LEFT JOIN cadastro AS c USING (cnpj)
        WHERE d.cnpj NOT IN (SELECT cnpj FROM confirmadas) AND d.forte
        GROUP BY d.cnpj, c.empresa ORDER BY avisos_fortes DESC LIMIT 25
    """)
    mostrar(banco, "2. Chapter 11: quem citou e se está confirmado (lista CHAPTER_11_CONFIRMADOS)", """
        SELECT left(coalesce(c.empresa, d.cnpj), 34) AS empresa, COUNT(*) AS avisos, MIN(d.data)::DATE AS primeiro,
               d.cnpj IN (SELECT cnpj FROM confirmadas) AS confirmada, left(arg_min(d.assunto, d.data), 60) AS exemplo
        FROM documentos_df AS d LEFT JOIN cadastro AS c USING (cnpj)
        WHERE d.evento = 'chapter 11' GROUP BY d.cnpj, c.empresa ORDER BY primeiro
    """)
    mostrar(banco, "3. Episódios por ano de início, só empresas com balanços no fundamentos-b3", """
        SELECT year(inicio) AS ano, COUNT(*) AS episodios, COUNT(*) FILTER (WHERE inicio_conhecido) AS data_conhecida,
               COUNT(*) FILTER (WHERE tipo = 'recuperacao judicial') AS rj,
               COUNT(*) FILTER (WHERE tipo = 'recuperacao extrajudicial') AS extrajudicial,
               COUNT(*) FILTER (WHERE tipo IN ('falencia', 'liquidacao')) AS falencia_liquidacao,
               COUNT(*) FILTER (WHERE tipo = 'chapter 11') AS chapter_11
        FROM quebras JOIN empresas_fundamentos USING (cnpj) GROUP BY ano ORDER BY ano
    """)
    filtro = " OR ".join(f"upper(strip_accents(empresa)) LIKE '{p}'" for p in CASOS_CONHECIDOS)
    mostrar(banco, "4. Casos conhecidos", f"""
        SELECT left(empresa, 26) AS empresa, episodio AS ep, inicio, inicio_conhecido AS data_ok, tipo,
               left(aviso_inicial, 52) AS aviso_inicial, ultimo_documento AS fim, documentos AS docs
        FROM quebras WHERE {filtro} ORDER BY empresa, inicio
    """)
    mostrar(banco, "5. Conferência: a data do cadastro cai dentro de algum episódio?", """
        SELECT c.situacao, COUNT(*) AS empresas,
               COUNT(*) FILTER (WHERE EXISTS (
                   SELECT 1 FROM quebras AS q WHERE q.cnpj = c.cnpj
                     AND c.situacao_desde BETWEEN q.inicio - INTERVAL 30 DAY AND q.ultimo_documento + INTERVAL 30 DAY
               )) AS dentro_de_um_episodio
        FROM cadastro AS c
        WHERE c.situacao IN ('EM RECUPERAÇÃO JUDICIAL OU EQUIVALENTE', 'EM RECUPERAÇÃO EXTRAJUDICIAL', 'FALIDA')
        GROUP BY ALL ORDER BY empresas DESC
    """)

    os.makedirs(os.path.dirname(SAIDA_CSV), exist_ok=True)
    banco.sql("SELECT q.* FROM quebras AS q JOIN empresas_fundamentos USING (cnpj) ORDER BY inicio").df().to_csv(
        SAIDA_CSV, index=False, sep=";", encoding="utf-8-sig")
    total = banco.sql("SELECT COUNT(*), COUNT(DISTINCT cnpj) FROM quebras").fetchall()[0]
    no_modelo = banco.sql("""
        SELECT COUNT(*), COUNT(DISTINCT cnpj), COUNT(*) FILTER (WHERE inicio_conhecido AND inicio >= '2011-01-01')
        FROM quebras JOIN empresas_fundamentos USING (cnpj)
    """).fetchall()[0]
    print(f"\nTabela quebras: {total[0]} episódios de {total[1]} empresas; {no_modelo[0]} episódios de "
          f"{no_modelo[1]} empresas com balanços no fundamentos-b3, dos quais {no_modelo[2]} começam de 2011 em "
          f"diante com data conhecida. Lista completa para conferir no Excel: {SAIDA_CSV}")
    banco.close()


if __name__ == "__main__":
    main()