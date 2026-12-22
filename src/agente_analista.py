"""Agentes de IA, etapa 2: o agente analista. Junta o modelo e a leitura dos documentos numa ficha por empresa.

Para cada empresa da lista do analista, o código monta um pacote com tudo o que já sabemos:
  - o modelo: posição no ranking, probabilidade de crise em 12 meses e o que mais pesou (em português simples);
  - o tamanho da empresa (ativo total e valor de mercado), para pesar o tamanho de cada fato;
  - a leitura do agente leitor: classificação, resumo e TODOS os sinais conferidos, inclusive os fracos e os
    "outro" (ex.: obrigações novas, incêndio, prejuízo), cada um com o trecho copiado do documento.

O código calcula a PRIORIDADE com regras fixas (a IA não decide):
  - alta: leitura "afundando", ou "misto" com probabilidade de 5% ou mais;
  - média: "misto" com probabilidade menor, probabilidade de 10% ou mais, ou empresa sem leitura;
  - baixa: as demais.
A IA (Gemini) escreve a ficha: por que a empresa está na lista, o que os documentos mostram (pesando o tamanho
dos valores frente ao tamanho da empresa), pontos de atenção e o que acompanhar. Ela também dá uma opinião
sobre a prioridade ("concordo", "subiria" ou "desceria"), que fica registrada, mas não muda a prioridade.

O código confere: todo número escrito na ficha precisa aparecer nos dados que a IA recebeu. Número que não
aparece (a IA fez conta ou inventou) é apontado na ficha. Ficha faltando também é apontada.
Para economizar a cota grátis (que conta pedidos, não tamanho), vão 8 empresas por pedido: 23 empresas = 3 pedidos.
As respostas ficam guardadas (tabela respostas_analista): rodar de novo com os mesmos dados não gasta cota.

Grava a tabela fichas em data/risco.duckdb e o relatório outputs/relatorio_analista.md
(abra no VS Code e aperte Ctrl+Shift+V para ver formatado). Não é recomendação de investimento.

Uso (de dentro da pasta risco-quebra-b3, depois do agente leitor, com a chave só na sessão):
    $s = Read-Host "Cole sua chave" -AsSecureString
    $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $s).Password
    python src/agente_analista.py
"""
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime

import duckdb
import pandas as pd

from agente_leitor import ESPERAS_SE_OCUPADO, MODELO, CotaDiariaEsgotada

BANCO = "data/risco.duckdb"
RELATORIO = "outputs/relatorio_analista.md"
EMPRESAS_POR_PEDIDO = 8
OPINIOES = {"concordo", "subiria", "desceria"}
ORDEM_PRIORIDADE = {"alta": 0, "média": 1, "baixa": 2}
NOMES = {  # o que cada variável do modelo quer dizer, para a IA e para o relatório
    "divida_ativo": "dívida dividida pelo ativo", "divida_curto_prazo_pct": "parte da dívida que vence em até 1 ano",
    "caixa_ativo": "caixa dividido pelo ativo", "patrimonio_ativo": "patrimônio líquido dividido pelo ativo",
    "patrimonio_negativo": "patrimônio líquido negativo (1 = sim)", "ebit_ativo": "lucro operacional / ativo",
    "lucro_ativo": "lucro líquido / ativo (negativo = prejuízo)", "receita_ativo": "receita dividida pelo ativo",
    "margem_ebit": "margem operacional", "ebit_divida": "lucro operacional dividido pela dívida",
    "caixa_divida_cp": "caixa dividido pela dívida de curto prazo",
    "liquidez_corrente": "ativos de curto prazo / contas a pagar no curto prazo",
    "mercado_sobre_mercado_mais_divida": "valor de mercado / (valor de mercado + dívida)",
    "giro_diario": "volume negociado por dia / valor de mercado", "dias_desde_balanco": "dias desde o último balanço",
    "retorno_12m": "retorno da ação em 12 meses", "volatilidade_12m": "volatilidade da ação em 12 meses",
    "queda_do_pico_12m": "queda da ação desde o maior preço em 12 meses", "retorno_3m": "retorno da ação em 3 meses",
    "crescimento_receita": "crescimento da receita em 12 meses", "crescimento_divida": "crescimento da dívida em 12 meses",
    "log_ativo": "tamanho da empresa (ativo total)", "log_valor_mercado": "valor de mercado",
}

INSTRUCOES = """Você é um analista de crédito sênior. Para cada empresa abaixo você recebe: o que diz um modelo
estatístico (probabilidade de a empresa entrar em recuperação judicial, extrajudicial ou falência em 12 meses, e o
que mais pesou), o tamanho da empresa, a leitura dos documentos que ela enviou à CVM (com sinais conferidos e
trechos copiados) e a prioridade calculada por regras fixas.
Escreva uma ficha curta por empresa, em português simples, para um analista que vai decidir onde aprofundar.
Regras:
  - use SOMENTE as informações recebidas; não use o que você sabe sobre a empresa por outras fontes;
  - não faça contas; ao citar um número, copie-o exatamente como aparece nos dados;
  - pese o tamanho dos valores frente ao ativo total: valores pequenos perto do tamanho da empresa pesam pouco;
  - sinais marcados como "fraco" ou "outro" também podem importar (obrigações novas, acidentes, prejuízo): diga
    quando importarem;
  - não é recomendação de investimento: não diga para comprar ou vender.
Responda SOMENTE com uma lista JSON, um objeto por empresa, com os campos:
  "id": o código da empresa, exatamente como recebido (ex.: "E1");
  "por_que_esta_na_lista": 1 ou 2 frases sobre o que o modelo viu;
  "o_que_os_documentos_mostram": 2 ou 3 frases;
  "pontos_de_atencao": lista de até 3 frases curtas;
  "o_que_acompanhar": lista de até 3 frases curtas (eventos ou documentos a vigiar nos próximos meses);
  "opiniao_sobre_prioridade": "concordo", "subiria" ou "desceria", sobre a prioridade calculada pelas regras;
  "motivo_da_opiniao": uma frase."""
VERSAO = hashlib.sha1(INSTRUCOES.encode("utf-8")).hexdigest()[:8]


def numero(valor, casas=1):
    """Número no formato brasileiro: 32.2 -> '32,2'."""
    return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def reais(valor):
    if valor is None or not math.isfinite(valor):
        return "não disponível"
    for limite, nome in [(1e9, "bilhões"), (1e6, "milhões"), (1e3, "mil")]:
        if abs(valor) >= limite:
            return f"R$ {numero(valor / limite)} {nome}"
    return f"R$ {numero(valor, 0)}"


def prioridade(classe, probabilidade):
    if classe == "afundando" or (classe == "misto" and probabilidade >= 0.05):
        return "alta"
    if classe == "misto" or probabilidade >= 0.10 or classe not in ("reagindo", "sem sinais claros"):
        return "média"
    return "baixa"


def motivo_legivel(texto):
    """'queda_do_pico_12m = -0.97 (+22.7 pts)' -> frase em português, com números no formato brasileiro."""
    achado = re.match(r"(\w+) = (\S+) \(([+-][\d.]+) pts\)", texto or "")
    if not achado:
        return None
    v, valor, pontos = achado.groups()
    if valor == "nan":
        valor = "sem dado no balanço"
    else:  # tamanho em logaritmo não diz nada para quem lê: mostra em reais
        valor = reais(math.exp(float(valor))) if v.startswith("log_") else numero(float(valor), 2)
    return f"{NOMES.get(v, v)}: {valor} (soma {numero(float(pontos))} pontos de risco)"


def pacote(i, e, sinais, total):
    """O texto com tudo o que a IA analista recebe sobre uma empresa."""
    anterior = "nova na lista" if pd.isna(e.posicao_anterior) else f"posição anterior: {int(e.posicao_anterior)}"
    linhas = [f"[E{i}] {e.empresa}",
              f"Prioridade pelas regras: {e.prioridade}",
              f"Modelo: posição {e.posicao} de {total} no ranking de risco ({anterior}); "
              f"probabilidade de crise em 12 meses: {numero(100 * e.probabilidade_12m)}%",
              f"Tamanho: ativo total de {reais(math.exp(e.log_ativo) if pd.notna(e.log_ativo) else None)}; "
              f"valor de mercado de {reais(math.exp(e.log_valor_mercado) if pd.notna(e.log_valor_mercado) else None)}",
              "O que mais pesou no modelo:"]
    linhas += [f"  - {m}" for m in map(motivo_legivel, [e.motivo_1, e.motivo_2, e.motivo_3]) if m]
    linhas += [f"Leitura dos documentos (classificação pelas regras): {e.classificacao_final} "
               f"(a IA leitora concluiu: {e.classificacao_ia or 'sem leitura'})",
               f"Resumo da leitura: {e.resumo or 'sem leitura'}",
               "Sinais encontrados nos documentos (conferidos):"]
    proprios = sinais[(sinais["cnpj"] == e.cnpj) & sinais["conferido"]].sort_values("data_documento")
    linhas += [f"  - {s.data_documento} | {s.direcao}, {'forte' if s.forte else 'fraco'} | {s.tipo} | "
               f"\"{s.trecho}\" | {s.explicacao}" for s in proprios.itertuples()] or ["  - nenhum"]
    return "\n".join(linhas)


def pedir_ia(texto):
    """Envia um lote de empresas ao Gemini e devolve o texto da resposta (espera se estiver ocupado)."""
    from google import genai
    from google.genai import types
    cliente = genai.Client()
    for tentativa, espera in enumerate([0] + ESPERAS_SE_OCUPADO):
        if espera:
            print(f"    IA ocupada; esperando {espera} s (tentativa {tentativa + 1})...")
            time.sleep(espera)
        try:
            resposta = cliente.models.generate_content(
                model=MODELO, contents=texto,
                config=types.GenerateContentConfig(system_instruction=INSTRUCOES,
                                                   response_mime_type="application/json", temperature=0))
            return resposta.text
        except Exception as erro:
            if "PerDay" in str(erro) or "per day" in str(erro):
                raise CotaDiariaEsgotada(str(erro)) from None
            ocupada = any(c in str(erro) for c in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            if not ocupada or tentativa == len(ESPERAS_SE_OCUPADO):
                raise


def numeros_do_texto(texto):
    """Os números de um texto, só com os dígitos ('R$ 1.250,5' -> '12505'); números de 1 dígito são ignorados."""
    return {re.sub(r"\D", "", n) for n in re.findall(r"\d[\d.,]*\d|\d", str(texto)) if len(re.sub(r"\D", "", n)) > 1}


def conferir(ficha, texto_recebido):
    """Problemas da ficha (vazio = conferida): opinião inválida ou números que não estão nos dados recebidos."""
    problemas = []
    if ficha.get("opiniao_sobre_prioridade") not in OPINIOES:
        problemas.append(f"opinião inválida: {ficha.get('opiniao_sobre_prioridade')}")
    escrito = " ".join(str(ficha.get(c) or "") for c in ["por_que_esta_na_lista", "o_que_os_documentos_mostram",
                                                         "pontos_de_atencao", "o_que_acompanhar",
                                                         "motivo_da_opiniao"])
    fora = sorted(numeros_do_texto(escrito) - numeros_do_texto(texto_recebido))
    if fora:
        problemas.append("números que não estão nos dados: " + ", ".join(fora))
    return problemas


def lista_de_frases(valor):
    return [str(v) for v in valor] if isinstance(valor, list) else ([str(valor)] if valor else [])


def main():
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Defina a chave GEMINI_API_KEY na sessão antes (veja o Uso no topo do arquivo).")
    banco = duckdb.connect(BANCO)
    tabelas = {t for (t,) in banco.sql("SELECT table_name FROM information_schema.tables").fetchall()}
    if not {"leituras", "sinais"} <= tabelas:
        raise SystemExit("Rode antes: python src/agente_leitor.py")
    total = banco.sql("SELECT COUNT(*) FROM ranking_hoje").fetchall()[0][0]
    data_foto = banco.sql("SELECT MAX(data_foto) FROM ranking_hoje").fetchall()[0][0]
    empresas = banco.sql("""
        SELECT r.posicao, r.posicao_anterior, r.empresa, r.cnpj, r.probabilidade_12m, r.log_ativo,
               r.log_valor_mercado, r.motivo_1, r.motivo_2, r.motivo_3,
               coalesce(l.classificacao_final, 'sem leitura') AS classificacao_final, l.classificacao_ia, l.resumo
        FROM ranking_hoje AS r LEFT JOIN leituras AS l USING (cnpj)
        WHERE r.lista_do_analista ORDER BY r.posicao""").df()
    sinais = banco.sql("SELECT * FROM sinais").df()
    empresas["prioridade"] = [prioridade(c, p) for c, p in zip(empresas["classificacao_final"],
                                                               empresas["probabilidade_12m"])]
    banco.execute("CREATE TABLE IF NOT EXISTS respostas_analista (lote VARCHAR, modelo VARCHAR, resposta VARCHAR, "
                  "escrita_em TIMESTAMP)")
    print(f"Agente analista ({MODELO}, instruções {VERSAO}): {len(empresas)} empresas, "
          f"{math.ceil(len(empresas) / EMPRESAS_POR_PEDIDO)} pedidos de até {EMPRESAS_POR_PEDIDO} empresas.")

    fichas = {}
    textos = {i: pacote(i, e, sinais, total) for i, e in enumerate(empresas.itertuples(), start=1)}
    for inicio in range(1, len(empresas) + 1, EMPRESAS_POR_PEDIDO):
        ids = list(range(inicio, min(inicio + EMPRESAS_POR_PEDIDO, len(empresas) + 1)))
        lote = "\n\n".join(textos[i] for i in ids)
        chave = hashlib.sha1(lote.encode("utf-8")).hexdigest()
        guardada = banco.execute("SELECT resposta FROM respostas_analista WHERE lote = ? AND modelo = ?",
                                 [chave, f"{MODELO} {VERSAO}"]).fetchall()
        if guardada:
            resposta = guardada[0][0]
        else:
            print(f"  pedindo as fichas das empresas {ids[0]} a {ids[-1]}...")
            try:
                resposta = pedir_ia(lote)
            except CotaDiariaEsgotada:
                print("\n*** A cota diária grátis do Gemini acabou. Ela volta por volta das 5h (horário de Brasília).")
                break
            banco.execute("INSERT INTO respostas_analista VALUES (?, ?, ?, ?)",
                          [chave, f"{MODELO} {VERSAO}", resposta, datetime.now()])
        try:
            dados = json.loads(resposta)
        except json.JSONDecodeError:
            dados = []
        if isinstance(dados, dict):  # às vezes a lista vem dentro de um objeto
            dados = next((v for v in dados.values() if isinstance(v, list)), [])
        for ficha in dados:
            if isinstance(ficha, dict) and str(ficha.get("id", "")).lstrip("E").isdigit():
                i = int(str(ficha["id"]).lstrip("E"))
                if i in ids:
                    fichas[i] = ficha

    linhas, relatorio = [], []
    for i, e in enumerate(empresas.itertuples(), start=1):
        ficha = fichas.get(i, {})
        problemas = conferir(ficha, textos[i]) if ficha else ["a IA não escreveu a ficha desta empresa"]
        linhas.append({"posicao": e.posicao, "empresa": e.empresa, "cnpj": e.cnpj,
                       "probabilidade_12m": e.probabilidade_12m, "classificacao_leitura": e.classificacao_final,
                       "prioridade": e.prioridade, "opiniao_ia": ficha.get("opiniao_sobre_prioridade", ""),
                       "motivo_opiniao": ficha.get("motivo_da_opiniao", ""),
                       "por_que_esta_na_lista": ficha.get("por_que_esta_na_lista", ""),
                       "o_que_os_documentos_mostram": ficha.get("o_que_os_documentos_mostram", ""),
                       "pontos_de_atencao": " | ".join(lista_de_frases(ficha.get("pontos_de_atencao"))),
                       "o_que_acompanhar": " | ".join(lista_de_frases(ficha.get("o_que_acompanhar"))),
                       "conferencia": "ok" if not problemas else "; ".join(problemas),
                       "modelo": f"{MODELO} {VERSAO}", "escrita_em": datetime.now()})
    tabela = pd.DataFrame(linhas)
    tabela["ordem"] = tabela["prioridade"].map(ORDEM_PRIORIDADE)
    tabela = tabela.sort_values(["ordem", "posicao"]).drop(columns="ordem")

    print("\n=== Prioridade pelas regras e opinião da IA ===")
    for f in tabela.itertuples():
        alerta = "" if f.conferencia == "ok" else f"  [CONFERIR: {f.conferencia}]"
        print(f"  {f.prioridade:5s} | {f.posicao:3d}. {f.empresa[:38]:38s} {100 * f.probabilidade_12m:5.1f}% | "
              f"leitura: {f.classificacao_leitura:17s} | IA: {f.opiniao_ia or '-'}{alerta}")
    print(f"\nFichas conferidas: {int((tabela['conferencia'] == 'ok').sum())} de {len(tabela)}")

    relatorio += [f"# Relatório do agente analista: foto de {data_foto}", "",
                  f"Gerado em {datetime.now():%d/%m/%Y %H:%M} com {MODELO} (instruções {VERSAO}). "
                  "A prioridade vem de regras fixas; a opinião da IA é só uma sugestão. "
                  "**Não é recomendação de investimento.**", "",
                  "| Prioridade | Posição | Empresa | Probabilidade | Leitura | Opinião da IA | Conferência |",
                  "|---|---|---|---|---|---|---|"]
    relatorio += [f"| {f.prioridade} | {f.posicao} | {f.empresa} | {numero(100 * f.probabilidade_12m)}% | "
                  f"{f.classificacao_leitura} | {f.opiniao_ia or '-'} | {'ok' if f.conferencia == 'ok' else 'conferir'} |"
                  for f in tabela.itertuples()]
    for f in tabela.itertuples():
        relatorio += ["", f"## {f.posicao}. {f.empresa} (prioridade {f.prioridade})", "",
                      f"**Modelo:** probabilidade de {numero(100 * f.probabilidade_12m)}% em 12 meses. "
                      f"**Leitura dos documentos:** {f.classificacao_leitura}.", "",
                      f"**Por que está na lista:** {f.por_que_esta_na_lista}", "",
                      f"**O que os documentos mostram:** {f.o_que_os_documentos_mostram}", "", "**Pontos de atenção:**"]
        relatorio += [f"- {p}" for p in f.pontos_de_atencao.split(" | ") if p] or ["- nenhum"]
        relatorio += ["", "**O que acompanhar:**"]
        relatorio += [f"- {p}" for p in f.o_que_acompanhar.split(" | ") if p] or ["- nada específico"]
        relatorio += ["", f"**Opinião da IA sobre a prioridade:** {f.opiniao_ia or '-'}. {f.motivo_opiniao}", "",
                      f"**Conferência dos números:** {f.conferencia}", "", "**Trechos dos documentos:**"]
        proprios = sinais[(sinais["cnpj"] == f.cnpj) & sinais["conferido"]].sort_values("data_documento")
        relatorio += [f"- {s.data_documento} ({s.direcao}, {'forte' if s.forte else 'fraco'}, {s.tipo}): "
                      f"\"{s.trecho}\"" for s in proprios.itertuples()] or ["- nenhum"]

    banco.register("fichas_df", tabela)
    banco.execute("CREATE OR REPLACE TABLE fichas AS SELECT * FROM fichas_df")
    banco.close()
    with open(RELATORIO, "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(relatorio) + "\n")
    print(f"Tabela fichas salva em {BANCO} e relatório em {RELATORIO}")


if __name__ == "__main__":
    main()