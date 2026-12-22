"""Fase 2a: a data exata de cada quebra, pelos avisos oficiais das empresas à CVM (base IPE).

A Fase 1 mostrou que o cadastro da CVM tem a data certa mas só da situação de hoje, e que o formulário
cadastral (FCA) tem o histórico mas com datas às vezes absurdas (Oi "desde 1980"). Esta etapa traz uma
quarta fonte oficial: a base IPE, com todos os documentos que as companhias entregam à CVM (fatos
relevantes, comunicados ao mercado, atas...). Quem pede recuperação judicial, recuperação extrajudicial,
falência ou Chapter 11 (a recuperação judicial dos Estados Unidos) é obrigado a avisar o mercado, e o aviso
fica registrado com a data de entrega.

O script baixa a IPE de 2010 em diante, procura os documentos que falam desses eventos e confere os casos
conhecidos. Também investiga as duas pendências da Fase 1: a Light sem histórico no FCA e as empresas
repetidas no cadastro. Ainda é exploração: a tabela de quebras é montada na Fase 2b.

Uso (de dentro da pasta risco-quebra-b3, depois de rodar src/explorar_quebras.py):
    python src/explorar_fatos_relevantes.py
"""
import datetime
import io
import os
import urllib.request
import zipfile

import duckdb

BANCO = "data/risco.duckdb"
PASTA_IPE = "data/cvm/ipe"
IPE_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/IPE/DADOS/ipe_cia_aberta_{ano}.zip"
PRIMEIRO_ANO = 2010
CASOS_CONHECIDOS = ["OI S%", "AMERICANAS%", "LIGHT S%", "GOL LINHAS%", "AZUL S%", "PDG REALTY%", "SARAIVA%",
                    "GRUPO CASAS BAHIA%", "VIA S%", "OSX BRASIL%", "ETERNIT%", "LUPATECH%", "MMX MINERA%"]

# Cada documento recebe um tipo de evento pelo assunto (sem acentos e em minúsculas); a ordem importa,
# porque "recuperacao extrajudicial" também contém "judicial".
TIPO_EVENTO = """CASE
    WHEN texto LIKE '%chapter 11%' THEN 'chapter 11'
    WHEN texto LIKE '%recuperacao extrajudicial%' THEN 'recuperacao extrajudicial'
    WHEN texto LIKE '%recuperacao judicial%' THEN 'recuperacao judicial'
    WHEN texto LIKE '%falencia%' OR texto LIKE '%autofalencia%' THEN 'falencia'
END"""


def baixar_ipe():
    """Baixa um arquivo por ano. Os anos fechados são baixados uma vez só; o ano atual, sempre de novo."""
    os.makedirs(PASTA_IPE, exist_ok=True)
    ano_atual = datetime.date.today().year
    for ano in range(PRIMEIRO_ANO, ano_atual + 1):
        destino = f"{PASTA_IPE}/ipe_cia_aberta_{ano}.csv"
        if os.path.exists(destino) and ano < ano_atual:
            continue
        try:
            pedido = urllib.request.Request(IPE_URL.format(ano=ano), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(pedido, timeout=180) as resposta:
                pacote = zipfile.ZipFile(io.BytesIO(resposta.read()))
        except OSError as erro:
            situacao = "usando a cópia salva" if os.path.exists(destino) else "ano fica de fora"
            print(f"  {ano}: não consegui baixar ({erro}); {situacao}")
            continue
        nome = next(n for n in pacote.namelist() if n.lower().endswith(".csv"))
        conteudo = pacote.read(nome)
        try:
            texto = conteudo.decode("utf-8")
        except UnicodeDecodeError:
            texto = conteudo.decode("cp1252")
        # newline="" mantém o fim de linha da CVM como está (sem virar \r\r\n no Windows)
        with open(destino, "w", encoding="utf-8", newline="") as arquivo:
            arquivo.write(texto)
        print(f"  {ano}: {texto.count(chr(10)) - 1} documentos baixados")


def mostrar(banco, titulo, sql, max_rows=60):
    print(f"\n=== {titulo} ===")
    banco.sql(sql).show(max_rows=max_rows, max_width=250)


def main():
    print("Baixando a base IPE da CVM (a primeira vez demora alguns minutos):")
    baixar_ipe()

    banco = duckdb.connect(BANCO)
    tabelas = [t for (t,) in banco.sql("SELECT table_name FROM information_schema.tables").fetchall()]
    if "cadastro_cvm" not in tabelas or "fca_geral" not in tabelas:
        raise SystemExit("Rode antes: python src/explorar_quebras.py (ele cria as tabelas cadastro_cvm e fca_geral)")

    # Alguns assuntos têm quebra de linha dentro das aspas; parallel=false deixa o DuckDB ler isso direito
    banco.execute(f"""
        CREATE OR REPLACE TABLE ipe AS
        SELECT * FROM read_csv('{PASTA_IPE}/ipe_cia_aberta_*.csv', sep=';', header=true, all_varchar=true,
                               quote='"', escape='"', union_by_name=true, strict_mode=false,
                               null_padding=true, parallel=false)
    """)
    colunas = [c for (c,) in banco.sql("SELECT column_name FROM (DESCRIBE ipe)").fetchall()]
    print(f"\nColunas da IPE: {colunas}")

    mostrar(banco, "1. Documentos por ano de entrega (confere se a leitura não perdeu nada)", """
        SELECT left(Data_Entrega, 4) AS ano, COUNT(*) AS documentos,
               COUNT(*) FILTER (WHERE try_cast(Data_Entrega AS DATE) IS NULL) AS data_ilegivel
        FROM ipe GROUP BY ano ORDER BY ano
    """)

    banco.execute(f"""
        CREATE OR REPLACE TABLE ipe_eventos AS
        WITH textos AS (
            SELECT *, regexp_replace(strip_accents(lower(concat_ws(' ', Categoria, Tipo, Especie, Assunto))),
                                     '[[:space:]]+', ' ', 'g') AS texto
            FROM ipe
        )
        SELECT regexp_replace(CNPJ_Companhia, '[^0-9]', '', 'g') AS cnpj, Nome_Companhia AS empresa,
               try_cast(Data_Entrega AS DATE) AS data_entrega, Categoria AS categoria, Tipo AS tipo,
               regexp_replace(Assunto, '[[:space:]]+', ' ', 'g') AS assunto, {TIPO_EVENTO} AS evento,
               texto LIKE '%pedido%' OR texto LIKE '%ajuiz%' OR texto LIKE '%requer%' OR texto LIKE '%protocol%'
                   OR texto LIKE '%deferi%' OR texto LIKE '%decret%' OR texto LIKE '%filing%' AS fala_de_inicio
        FROM textos WHERE {TIPO_EVENTO} IS NOT NULL
    """)

    mostrar(banco, "2. Documentos sobre quebras, por tipo de evento", """
        SELECT evento, COUNT(*) AS documentos, COUNT(DISTINCT cnpj) AS empresas,
               COUNT(*) FILTER (WHERE fala_de_inicio) AS falam_de_pedido_ou_decisao
        FROM ipe_eventos GROUP BY evento ORDER BY documentos DESC
    """)
    mostrar(banco, "3. Em que categoria de documento esses avisos aparecem", """
        SELECT categoria, COUNT(*) AS documentos, COUNT(DISTINCT cnpj) AS empresas
        FROM ipe_eventos GROUP BY categoria ORDER BY documentos DESC LIMIT 15
    """)
    mostrar(banco, "4. Assuntos mais comuns entre os que falam de pedido ou decisão", """
        SELECT evento, left(assunto, 90) AS assunto, COUNT(*) AS documentos
        FROM ipe_eventos WHERE fala_de_inicio GROUP BY ALL ORDER BY documentos DESC LIMIT 25
    """)

    filtro = " OR ".join(f"upper(strip_accents(empresa)) LIKE '{p}'" for p in CASOS_CONHECIDOS)
    mostrar(banco, "5. Casos conhecidos: primeiro aviso de cada tipo de evento, por ano", f"""
        SELECT left(empresa, 26) AS empresa, evento, year(data_entrega) AS ano, MIN(data_entrega) AS primeiro_aviso,
               COUNT(*) AS avisos, left(arg_min(assunto, data_entrega), 70) AS assunto_do_primeiro
        FROM ipe_eventos WHERE {filtro}
        GROUP BY ALL ORDER BY empresa, primeiro_aviso
    """, max_rows=120)

    mostrar(banco, "6. Light: o que o FCA registrou ano a ano", """
        SELECT f.Data_Referencia, f.Situacao_Emissor, f.Data_Situacao_Emissor
        FROM fca_geral AS f
        JOIN (SELECT DISTINCT regexp_replace(CNPJ_CIA, '[^0-9]', '', 'g') AS cnpj FROM cadastro_cvm
              WHERE DENOM_SOCIAL LIKE 'LIGHT S%') AS l
          ON regexp_replace(f.CNPJ_Companhia, '[^0-9]', '', 'g') = l.cnpj
        ORDER BY f.Data_Referencia
    """)
    mostrar(banco, "7. Cadastro: o mesmo CNPJ em mais de uma linha", """
        SELECT regexp_replace(CNPJ_CIA, '[^0-9]', '', 'g') AS cnpj, COUNT(*) AS linhas,
               string_agg(left(DENOM_SOCIAL, 30) || ' [' || coalesce(SIT_EMISSOR, 'sem situação') || ']', ' | ')
                   AS registros
        FROM cadastro_cvm GROUP BY cnpj HAVING COUNT(*) > 1 ORDER BY linhas DESC LIMIT 15
    """)
    print("\nTotal de CNPJs repetidos no cadastro: " + str(banco.sql("""
        SELECT COUNT(*) FROM (SELECT 1 FROM cadastro_cvm GROUP BY regexp_replace(CNPJ_CIA, '[^0-9]', '', 'g')
                              HAVING COUNT(*) > 1)
    """).fetchall()[0][0]))

    banco.close()
    print(f"\nTabelas ipe e ipe_eventos salvas em {BANCO}")


if __name__ == "__main__":
    main()