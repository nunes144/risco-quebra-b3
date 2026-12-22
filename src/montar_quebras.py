"""Fase 2b: a tabela de quebras, com a data de início de cada episódio, só com fontes oficiais.

"Quebra" neste projeto é o início de um episódio de crise grave da empresa: pedido de recuperação judicial,
pedido de recuperação extrajudicial, falência (ou liquidação) ou Chapter 11 (a recuperação judicial dos EUA).

A Fase 2a mostrou o que cada fonte oficial tem de bom e de ruim:
  - Os avisos à CVM (base IPE) têm a data exata, mas muitos só citam a recuperação de passagem
    ("relatório mensal", "aditamento ao plano"), e a palavra "falência" aparece em falências de
    subsidiárias e em tribunais americanos ("Tribunal de Falências de Nova York").
  - A CVM tem categorias próprias para empresas em recuperação ou falência: o primeiro documento nessas
    categorias marca que o episódio começou.
  - O cadastro tem a data da situação atual (ex.: Americanas em recuperação desde 19/01/2023).
  - O FCA não serve: a Light aparece em "Fase Operacional" mesmo durante a recuperação de 2023.
  - O mesmo CNPJ aparece em várias linhas do cadastro (140 casos), então ele é deduplicado.

A regra, empresa por empresa, em ordem de data:
  1. Um episódio começa no primeiro aviso "forte" (pedido, ajuizamento, deferimento, autofalência,
     Chapter 11, data do cadastro) ou no primeiro documento numa categoria própria de recuperação/falência.
  2. Enquanto a empresa continua mandando documentos sobre o assunto (sem passar 18 meses calada), é o
     mesmo episódio.
  3. Começa um episódio novo se: depois de 18 meses sem nenhum documento, aparece um aviso forte ou de
     categoria própria; ou aparece um aviso forte 24 meses ou mais depois do início do episódio anterior
     (ex.: o segundo pedido da Oi, em 2023).

Uso (de dentro da pasta risco-quebra-b3, depois das Fases 1 e 2a):
    python src/montar_quebras.py
"""
import duckdb
import pandas as pd

BANCO = "data/risco.duckdb"
BANCO_FUNDAMENTOS = "../fundamentos-b3/data/fundamentos.duckdb"
SILENCIO_QUE_ENCERRA = pd.Timedelta(days=548)  # 18 meses
NOVO_PEDIDO_APOS = pd.Timedelta(days=730)  # 24 meses
SITUACOES_DE_QUEBRA = {
    "EM RECUPERAÇÃO JUDICIAL OU EQUIVALENTE": "recuperacao judicial",
    "EM RECUPERAÇÃO EXTRAJUDICIAL": "recuperacao extrajudicial",
    "FALIDA": "falencia",
    "LIQUIDAÇÃO EXTRAJUDICIAL": "liquidacao",
    "EM LIQUIDAÇÃO JUDICIAL": "liquidacao",
}
CASOS_CONHECIDOS = ["OI S%", "AMERICANAS%", "LIGHT S.A%", "GOL LINHAS%", "AZUL S%", "PDG REALTY%", "SARAIVA%",
                    "GRUPO CASAS BAHIA%", "OSX BRASIL%", "ETERNIT%", "LUPATECH%", "MMX MINERA%"]

# Todo documento da IPE sobre o assunto, já classificado. "forte" = marca o início de um episódio;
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
        regexp_matches(a, '(subsidiari|controlad|\\bspe\\b)') AND NOT regexp_matches(a, 'companhia') AS so_de_subsidiaria,
        regexp_matches(a, '(encerra|aditamento|relatorio|esclarec|cumprimento|chapter 15|capitulo 15)') AS acompanhamento
    FROM base
    WHERE texto LIKE '%chapter 11%' OR texto LIKE '%recuperacao judicial%' OR texto LIKE '%recuperacao extrajudicial%'
       OR texto LIKE '%falencia%'
)
SELECT cnpj, data, evento, assunto, categoria,
       NOT so_de_subsidiaria AND NOT acompanhamento AND (
           (evento = 'chapter 11')
           OR (evento LIKE 'recuperacao%' AND regexp_matches(a, '(pedido|ajuiz|deferi|protocol|requer)'))
           OR (evento = 'falencia' AND (c = 'sentenca de falencia' OR regexp_matches(a, '(autofalencia|decret)')))
       ) AS forte
FROM classificados WHERE data IS NOT NULL
"""


def montar_episodios(documentos):
    """Percorre os documentos de cada empresa em ordem de data e separa os episódios pela regra do docstring."""
    episodios = []
    for cnpj, docs in documentos.sort_values(["cnpj", "data"]).groupby("cnpj", sort=False):
        atual, ultimo_documento = None, None
        for doc in docs.itertuples():
            pode_abrir = doc.forte or doc.categoria
            if atual is None:
                abrir = pode_abrir
            else:
                calada = doc.data - ultimo_documento >= SILENCIO_QUE_ENCERRA
                abrir = (calada and pode_abrir) or (doc.forte and doc.data - atual["inicio"] >= NOVO_PEDIDO_APOS)
            if abrir:
                atual = {"cnpj": cnpj, "inicio": doc.data, "tipo": doc.evento, "fonte": doc.fonte,
                         "aviso_inicial": doc.assunto, "inicio_forte": bool(doc.forte),
                         "ultimo_documento": doc.data, "documentos": 0, "eventos": set()}
                episodios.append(atual)
            if atual is not None and (abrir or doc.data - ultimo_documento < SILENCIO_QUE_ENCERRA):
                atual["ultimo_documento"] = doc.data
                atual["documentos"] += 1
                atual["eventos"].add(doc.evento)
            ultimo_documento = doc.data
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
    if "ipe" not in tabelas or "cadastro_cvm" not in tabelas:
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
    print(f"Documentos sobre quebras: {len(documentos)} ({int(documentos['forte'].sum())} fortes, "
          f"{int(documentos['categoria'].sum())} em categoria própria), de {documentos['cnpj'].nunique()} empresas")

    episodios = montar_episodios(documentos)
    banco.register("episodios_df", episodios)
    banco.execute("""
        CREATE OR REPLACE TABLE quebras AS
        SELECT e.cnpj, coalesce(c.empresa, i.empresa) AS empresa, e.episodio, CAST(e.inicio AS DATE) AS inicio,
               e.tipo, e.fonte, e.inicio_forte, e.aviso_inicial, CAST(e.ultimo_documento AS DATE) AS ultimo_documento,
               e.documentos, e.eventos
        FROM episodios_df AS e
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

    mostrar(banco, "1. Episódios por ano de início e tipo (todas as empresas registradas na CVM)", """
        PIVOT (SELECT year(inicio) AS ano, tipo FROM quebras) ON tipo USING COUNT(*) GROUP BY ano ORDER BY ano
    """)
    mostrar(banco, "2. Só as empresas com balanços no fundamentos-b3 (as que o modelo pode usar)", """
        SELECT year(q.inicio) AS ano, COUNT(*) AS episodios, string_agg(left(q.empresa, 22), ' | ') AS empresas
        FROM quebras AS q JOIN empresas_fundamentos USING (cnpj) GROUP BY ano ORDER BY ano
    """)
    filtro = " OR ".join(f"upper(strip_accents(empresa)) LIKE '{p}'" for p in CASOS_CONHECIDOS)
    mostrar(banco, "3. Casos conhecidos", f"""
        SELECT left(empresa, 26) AS empresa, episodio AS ep, inicio, tipo, fonte, left(aviso_inicial, 60) AS aviso_inicial,
               ultimo_documento, documentos AS docs
        FROM quebras WHERE {filtro} ORDER BY empresa, inicio
    """)
    mostrar(banco, "4. Conferência: empresas que o cadastro diz estar em quebra hoje", """
        SELECT c.situacao, COUNT(*) AS empresas,
               COUNT(*) FILTER (WHERE q.cnpj IS NOT NULL) AS com_episodio,
               COUNT(*) FILTER (WHERE q.inicio <= c.situacao_desde) AS episodio_comeca_antes_ou_no_dia
        FROM cadastro AS c
        LEFT JOIN (SELECT cnpj, MAX(inicio) AS inicio FROM quebras GROUP BY cnpj) AS q USING (cnpj)
        WHERE c.situacao IN ('EM RECUPERAÇÃO JUDICIAL OU EQUIVALENTE', 'EM RECUPERAÇÃO EXTRAJUDICIAL', 'FALIDA')
        GROUP BY ALL ORDER BY empresas DESC
    """)
    mostrar(banco, "5. Episódios que começaram só pela categoria da CVM, sem aviso forte (conferir à mão)", """
        SELECT left(empresa, 30) AS empresa, inicio, tipo, left(aviso_inicial, 70) AS aviso_inicial, documentos AS docs
        FROM quebras JOIN empresas_fundamentos USING (cnpj) WHERE NOT inicio_forte ORDER BY inicio
    """)

    total = banco.sql("SELECT COUNT(*), COUNT(DISTINCT cnpj) FROM quebras").fetchall()[0]
    no_modelo = banco.sql("SELECT COUNT(*), COUNT(DISTINCT cnpj) FROM quebras JOIN empresas_fundamentos USING (cnpj)"
                          ).fetchall()[0]
    print(f"\nTabela quebras: {total[0]} episódios de {total[1]} empresas; "
          f"{no_modelo[0]} episódios de {no_modelo[1]} empresas com balanços no fundamentos-b3")
    banco.close()


if __name__ == "__main__":
    main()