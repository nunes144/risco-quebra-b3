"""Fase 1: onde a CVM registra que uma empresa quebrou, e desde quando.

O modelo vai aprender com exemplos do passado: "esta empresa entrou em recuperação judicial (ou faliu) nos
12 meses seguintes" ou "não entrou". Antes de montar esses exemplos, é preciso saber QUANDO cada quebra
aconteceu, só com fonte oficial. Este script explora três fontes da CVM e compara o que cada uma diz:

  1. Cadastro de companhias (cad_cia_aberta.csv): uma linha por empresa, inclusive as que já saíram da bolsa.
     Traz a situação ATUAL do emissor (ex.: "EM RECUPERAÇÃO JUDICIAL OU EQUIVALENTE") e desde quando, e o
     motivo do cancelamento do registro (ex.: falência). Só mostra a situação de hoje, não o histórico.
  2. Formulário cadastral (FCA), um por ano desde 2010, já baixado pelo fundamentos-b3: cada versão do
     formulário registra a situação do emissor naquela época. É o histórico.
  3. O nome da empresa nos balanços (fundamentos-b3): a CVM acrescenta "EM RECUPERAÇÃO JUDICIAL" ao nome.

No fim, confere casos conhecidos (Oi, Americanas, Light, Gol...) nas três fontes. Este script só explora;
a lista de quebras com datas é montada na próxima etapa, com a regra que esta exploração indicar.

Uso (de dentro da pasta risco-quebra-b3, com a pasta fundamentos-b3 ao lado):
    python src/explorar_quebras.py
"""
import os
import urllib.request

import duckdb

DADOS_FUNDAMENTOS = "../fundamentos-b3/data"
BANCO_FUNDAMENTOS = f"{DADOS_FUNDAMENTOS}/fundamentos.duckdb"
BANCO = "data/risco.duckdb"
CADASTRO_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/CAD/DADOS/cad_cia_aberta.csv"
CADASTRO_ARQUIVO = "data/cvm/cad_cia_aberta.csv"
CASOS_CONHECIDOS = ["OI S.A.%", "AMERICANAS%", "LIGHT S.A.%", "GOL LINHAS%", "AZUL S.A.%", "PDG REALTY%",
                    "SARAIVA%", "GRUPO CASAS BAHIA%", "OSX BRASIL%", "ETERNIT%", "LUPATECH%", "MMX MINERACAO%"]
PALAVRAS_QUEBRA = ["RECUPERA", "FALIDA", "FALÊNCIA", "FALENCIA", "LIQUIDA"]


def baixar_cadastro():
    """Baixa o cadastro da CVM de novo a cada execução e grava em UTF-8 (a CVM usa a codificação do Windows)."""
    os.makedirs(os.path.dirname(CADASTRO_ARQUIVO), exist_ok=True)
    pedido = urllib.request.Request(CADASTRO_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(pedido, timeout=120) as resposta:
        conteudo = resposta.read()
    try:
        texto = conteudo.decode("utf-8")
    except UnicodeDecodeError:
        texto = conteudo.decode("cp1252")
    # newline="" impede o Windows de trocar o fim de linha \r\n da CVM por \r\r\n, que quebra a leitura
    with open(CADASTRO_ARQUIVO, "w", encoding="utf-8", newline="") as arquivo:
        arquivo.write(texto)
    return texto.count("\n")


def coluna(banco, tabela, *pedacos, sem=None):
    """Acha o nome de uma coluna pelo pedaço do nome (os nomes da CVM mudam um pouco entre arquivos)."""
    for (nome,) in banco.sql(f"SELECT column_name FROM (DESCRIBE {tabela})").fetchall():
        minusculo = nome.lower()
        if all(p in minusculo for p in pedacos) and not (sem and sem in minusculo):
            return nome
    raise SystemExit(f"Não achei em {tabela} uma coluna com {pedacos}. Colunas: "
                     f"{[n for (n,) in banco.sql(f'SELECT column_name FROM (DESCRIBE {tabela})').fetchall()]}")


def mostrar(banco, titulo, sql, max_rows=40):
    print(f"\n=== {titulo} ===")
    banco.sql(sql).show(max_rows=max_rows, max_width=250)


def main():
    if not os.path.exists(BANCO_FUNDAMENTOS):
        raise SystemExit(f"Não achei {BANCO_FUNDAMENTOS}. A pasta fundamentos-b3 tem que estar ao lado desta.")
    try:
        print(f"Baixando o cadastro da CVM: {baixar_cadastro()} linhas")
    except OSError as erro:
        if not os.path.exists(CADASTRO_ARQUIVO):
            raise SystemExit(f"Não consegui baixar o cadastro ({erro}) e não há cópia salva.")
        print(f"Não consegui baixar o cadastro ({erro}); usando a cópia salva em {CADASTRO_ARQUIVO}")

    os.makedirs(os.path.dirname(BANCO), exist_ok=True)
    banco = duckdb.connect(BANCO)
    banco.execute(f"ATTACH '{BANCO_FUNDAMENTOS}' AS f (READ_ONLY)")
    banco.execute(f"""
        CREATE OR REPLACE TABLE cadastro_cvm AS
        SELECT * FROM read_csv('{CADASTRO_ARQUIVO}', sep=';', header=true, all_varchar=true,
                               quote='', escape='', strict_mode=false, null_padding=true)
    """)
    banco.execute(f"""
        CREATE OR REPLACE TABLE fca_geral AS
        SELECT * FROM read_csv('{DADOS_FUNDAMENTOS}/cvm/fca/*/fca_cia_aberta_geral_*.csv', sep=';', header=true,
                               all_varchar=true, quote='', escape='', filename=true, union_by_name=true,
                               strict_mode=false, null_padding=true)
    """)

    linhas = banco.sql("SELECT COUNT(*) FROM cadastro_cvm").fetchall()[0][0]
    formularios = banco.sql("SELECT COUNT(*) FROM fca_geral").fetchall()[0][0]
    print(f"Cadastro: {linhas} empresas lidas; FCA geral: {formularios} formulários lidos")

    c_cnpj, c_nome = coluna(banco, "cadastro_cvm", "cnpj"), coluna(banco, "cadastro_cvm", "denom_social")
    c_sit = coluna(banco, "cadastro_cvm", "sit_emissor", sem="dt_")
    c_sit_data = coluna(banco, "cadastro_cvm", "dt_ini_sit_emissor")
    c_motivo, c_cancel = coluna(banco, "cadastro_cvm", "motivo_cancel"), coluna(banco, "cadastro_cvm", "dt_cancel")
    f_cnpj = coluna(banco, "fca_geral", "cnpj")
    f_sit = coluna(banco, "fca_geral", "situacao_emissor", sem="data")
    f_sit_data = coluna(banco, "fca_geral", "situacao_emissor", "data")
    f_ref = coluna(banco, "fca_geral", "data_referencia")
    print(f"\nColunas usadas: cadastro {c_cnpj}, {c_nome}, {c_sit}, {c_sit_data}, {c_motivo}, {c_cancel}; "
          f"FCA {f_cnpj}, {f_sit}, {f_sit_data}, {f_ref}")

    mostrar(banco, "1. Cadastro: situação ATUAL do emissor", f"""
        SELECT {c_sit} AS situacao_emissor, COUNT(*) AS empresas FROM cadastro_cvm GROUP BY ALL ORDER BY empresas DESC
    """)
    mostrar(banco, "2. Cadastro: motivo do cancelamento do registro (empresas que saíram)", f"""
        SELECT {c_motivo} AS motivo_cancelamento, COUNT(*) AS empresas FROM cadastro_cvm
        WHERE {c_motivo} IS NOT NULL AND trim({c_motivo}) <> '' GROUP BY ALL ORDER BY empresas DESC LIMIT 25
    """)
    mostrar(banco, "3. FCA (2010 em diante): situações do emissor ao longo dos anos", f"""
        SELECT {f_sit} AS situacao_emissor, COUNT(*) AS formularios, COUNT(DISTINCT {f_cnpj}) AS empresas,
               MIN({f_ref}) AS primeiro_formulario, MAX({f_ref}) AS ultimo_formulario
        FROM fca_geral GROUP BY ALL ORDER BY empresas DESC
    """)

    filtro_nome = " OR ".join(f"upper(empresa) LIKE '%{p}%'" for p in PALAVRAS_QUEBRA)
    mostrar(banco, "4. Balanços (fundamentos-b3): empresas cujo nome passou a indicar quebra, por ano", f"""
        WITH primeira AS (
            SELECT cnpj, MIN(data_primeira_versao) AS data FROM f.balancos WHERE {filtro_nome} GROUP BY cnpj
        )
        SELECT year(data) AS ano, COUNT(*) AS empresas FROM primeira GROUP BY ano ORDER BY ano
    """)

    filtro_casos = " OR ".join(f"upper(nome) LIKE '{p}'" for p in CASOS_CONHECIDOS)
    mostrar(banco, "5. Casos conhecidos nas três fontes", f"""
        WITH nomes AS (
            SELECT cnpj, arg_max(empresa, data_referencia) AS nome FROM f.balancos GROUP BY cnpj
        ),
        casos AS (SELECT * FROM nomes WHERE {filtro_casos}),
        historico_fca AS (
            SELECT regexp_replace({f_cnpj}, '[^0-9]', '', 'g') AS so_numeros, {f_sit} AS situacao,
                   MIN({f_sit_data}) AS desde, MIN({f_ref}) AS primeiro_formulario
            FROM fca_geral WHERE {f_sit} NOT ILIKE '%operacional%' GROUP BY ALL
        ),
        nome_quebra AS (
            SELECT cnpj, MIN(data_primeira_versao) AS nome_mudou_em FROM f.balancos WHERE {filtro_nome} GROUP BY cnpj
        )
        SELECT left(c.nome, 28) AS empresa, left(cad.{c_sit}, 32) AS situacao_hoje, cad.{c_sit_data} AS desde_hoje,
               left(cad.{c_motivo}, 22) AS cancelamento, cad.{c_cancel} AS cancelado_em,
               string_agg(left(h.situacao, 24) || ' desde ' || coalesce(h.desde, '?'), ' | ' ORDER BY h.desde)
                   AS historico_fca,
               n.nome_mudou_em
        FROM casos AS c
        LEFT JOIN cadastro_cvm AS cad ON regexp_replace(cad.{c_cnpj}, '[^0-9]', '', 'g')
                                         = regexp_replace(c.cnpj, '[^0-9]', '', 'g')
        LEFT JOIN historico_fca AS h ON h.so_numeros = regexp_replace(c.cnpj, '[^0-9]', '', 'g')
        LEFT JOIN nome_quebra AS n ON n.cnpj = c.cnpj
        GROUP BY ALL ORDER BY empresa
    """)

    banco.close()
    print(f"\nTabelas cadastro_cvm e fca_geral salvas em {BANCO} (o banco do fundamentos-b3 só foi lido)")


if __name__ == "__main__":
    main()