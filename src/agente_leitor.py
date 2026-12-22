"""Agentes de IA, etapa 1: o agente leitor. Lê os documentos recentes das empresas da lista do analista.

O modelo de machine learning só vê números. Muitos sinais de crise aparecem antes em TEXTO, nos documentos que
as empresas mandam à CVM: renegociação de dívida, pedido de waiver (perdão dos credores por descumprir uma
regra do contrato de dívida), contratação de assessor de reestruturação, vencimentos sem dinheiro para pagar.

O que cada parte faz:
  - o código escolhe os documentos: para cada empresa da lista do analista (tabela ranking_hoje), até 8
    documentos dos últimos 12 meses, com prioridade para fatos relevantes, depois comunicados ao mercado,
    atas do conselho e aditamentos de debêntures; baixa cada um da CVM (guardando em data/documentos, para
    não baixar de novo) e extrai o texto do PDF;
  - a IA (Gemini) lê, escreve um resumo e lista TODOS os sinais que encontrar, de piora e de melhora. Para
    cada sinal ela diz só o TIPO (de uma lista fixa) e copia o TRECHO do documento que o justifica;
  - o código confere: o trecho está mesmo no documento citado? o tipo existe? Sinal que não passa é recusado;
  - o código classifica, a partir dos sinais conferidos. Cada tipo tem direção (piora ou melhora) e força
    fixas, definidas aqui e não pela IA. Só sinais fortes contam: só de piora = "afundando"; só de melhora =
    "reagindo"; dos dois lados = "misto"; nenhum = "sem sinais claros". A opinião da IA fica guardada à parte
    (classificacao_ia), para comparar.
A IA NÃO recebe a probabilidade nem a posição do modelo, para ler os documentos sem ser influenciada. Juntar as
duas visões é o trabalho do próximo agente (o analista). Quem decide continua sendo o analista humano.

As respostas da IA ficam guardadas na tabela respostas_ia: rodar de novo com os mesmos documentos e as mesmas
instruções não paga de novo (se as instruções mudarem, a IA é chamada outra vez).
Grava as tabelas leituras e sinais em data/risco.duckdb e outputs/leituras_agente.csv.

Uso (de dentro da pasta risco-quebra-b3, depois da Fase 7, com a chave só na sessão):
    $s = Read-Host "Cole sua chave" -AsSecureString
    $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $s).Password
    python src/agente_leitor.py 3      (só as 3 primeiras da lista, para testar)
    python src/agente_leitor.py        (a lista do analista inteira)
"""
import hashlib
import io
import json
import logging
import os
import re
import sys
import time
import unicodedata
import urllib.request
import zipfile
from datetime import datetime

import duckdb
import pandas as pd
from pypdf import PdfReader

BANCO = "data/risco.duckdb"
PASTA = "data/documentos"
CSV = "outputs/leituras_agente.csv"
MODELO = "gemini-3.5-flash"
MAX_DOCUMENTOS = 8
MAX_CARACTERES = 12000     # por documento; fatos relevantes cabem inteiros, aditamentos longos são cortados
PAUSA_DOWNLOAD = 1         # segundos entre downloads, para não sobrecarregar o site da CVM
ESPERAS_SE_OCUPADO = [10, 30, 60]   # só para "ocupada" ou limite por minuto; a cota diária não volta em segundos
CLASSES = {"afundando", "reagindo", "misto", "sem sinais claros"}
# tipo: (direção, forte?, definição). Direção e força são decididas aqui, não pela IA, e mudá-las não paga a IA.
TIPOS = {
    "renegociacao_de_divida": ("piora", True, "mudança nas condições da dívida porque a empresa não conseguiria "
                               "pagar como combinado: carência, desconto, alongamento pedido aos credores, entrega "
                               "de imóveis, estoques ou recebíveis para pagar dívida"),
    "waiver_ou_covenant": ("piora", True, "descumprimento de covenant (regra do contrato de dívida) ou pedido de "
                           "waiver (perdão dos credores por descumprir)"),
    "assessor_de_reestruturacao": ("piora", True, "contratação de assessor financeiro ou jurídico para reestruturar"),
    "atraso_de_pagamento": ("piora", True, "juros ou principal não pagos no vencimento"),
    "vencimento_sem_recursos": ("piora", True, "dívida relevante vencendo sem dinheiro ou fonte definida"),
    "rebaixamento_de_rating": ("piora", True, "agência de rating rebaixou a nota de crédito"),
    "continuidade_operacional": ("piora", True, "dúvida sobre a continuidade operacional (going concern)"),
    "atraso_de_demonstracoes": ("piora", True, "adiamento ou atraso na entrega do ITR ou da DFP (balanços)"),
    "troca_de_executivos": ("piora", False, "saída do presidente, do diretor financeiro ou de conselheiros"),
    "processo_relevante": ("piora", False, "processo judicial, arbitragem ou multa relevante"),
    "grupamento_por_cotacao_minima": ("piora", False, "grupamento de ações porque a cotação caiu abaixo do mínimo "
                                      "exigido pela B3"),
    "aumento_de_capital": ("melhora", True, "aumento de capital já realizado, com dinheiro novo dos acionistas"),
    "venda_de_ativos": ("melhora", True, "venda de ativo ou participação já concluída, com dinheiro recebido"),
    "refinanciamento_concluido": ("melhora", False, "nova dívida em condições normais de mercado, já captada, para "
                                   "trocar dívida que vence (não é renegociação forçada)"),
    "quitacao_de_divida": ("melhora", True, "pagamento antecipado ou resgate integral de dívida"),
    "outro": ("neutro", False, "outro fato que importa para a capacidade de pagar a dívida"),
}

INSTRUCOES = f"""Você é um analista de crédito. Vai receber os documentos recentes que uma companhia aberta
brasileira enviou à CVM. Liste os fatos que mostram se a capacidade da empresa de pagar as dívidas está piorando ou melhorando.
Use SOMENTE o que está escrito nos documentos. Não use o que você sabe sobre a empresa por outras fontes.
Liste TODOS os sinais que encontrar, de piora e de melhora, mesmo os que vão contra a sua conclusão.
Só conte fatos já acontecidos ou decididos; intenções ("pretende", "avalia", "estuda") não são sinais.
Tipos de sinal (use exatamente um destes nomes):
{chr(10).join(f"  - {t}: {d}" for t, (_, _, d) in TIPOS.items())}
Responda SOMENTE com um objeto JSON com os campos:
  "classificacao": a sua conclusão: "afundando", "reagindo", "misto" (sinais fortes dos dois lados) ou
     "sem sinais claros" (documentos de rotina);
  "resumo": de 2 a 4 frases em português simples, para quem não é do mercado financeiro;
  "sinais": uma lista (pode ser vazia), cada item com:
     "tipo": um dos nomes acima;
     "documento": o código do documento, como "D1";
     "trecho": de 8 a 40 palavras COPIADAS EXATAMENTE do documento, sem reticências e sem mudar nada;
     "explicacao": uma frase curta dizendo por que isso importa."""
VERSAO = hashlib.sha1(INSTRUCOES.encode("utf-8")).hexdigest()[:8]   # muda só se o texto lido pela IA mudar


class CotaDiariaEsgotada(Exception):
    """O plano gratuito do Gemini tem um limite de pedidos por dia; esperar segundos não adianta."""


def so_letras(texto):
    """Só letras e números, sem acento e em minúsculas: o PDF quebra linhas e hifeniza palavras."""
    texto = unicodedata.normalize("NFKD", str(texto))
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in texto if not unicodedata.combining(c)).lower())


def baixar(doc):
    """Bytes do documento, do disco se já foi baixado, senão da CVM."""
    caminho = os.path.join(PASTA, f"{doc['protocolo']}_{doc['versao']}.bin")
    if not os.path.exists(caminho):
        pedido = urllib.request.Request(doc["link"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(pedido, timeout=60) as resposta:
            conteudo = resposta.read()
        with open(caminho, "wb") as arquivo:
            arquivo.write(conteudo)
        time.sleep(PAUSA_DOWNLOAD)
    with open(caminho, "rb") as arquivo:
        return arquivo.read()


def extrair_texto(conteudo):
    """Texto do PDF (ou do primeiro PDF dentro de um zip). Vazio se não for PDF ou se for imagem escaneada."""
    if conteudo[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(conteudo)) as pacote:
            pdfs = [n for n in pacote.namelist() if n.lower().endswith(".pdf")]
            if not pdfs:
                return ""
            conteudo = pacote.read(pdfs[0])
    if b"%PDF" not in conteudo[:1024]:
        return ""
    texto = "\n".join((pagina.extract_text() or "") for pagina in PdfReader(io.BytesIO(conteudo)).pages)
    return re.sub(r"[ \t]+", " ", texto).strip()


def chamar_ia(empresa, documentos):
    """Envia os documentos ao Gemini e devolve o texto da resposta; espera e tenta de novo se estiver ocupado."""
    from google import genai
    from google.genai import types
    partes = [f"EMPRESA: {empresa}\n"]
    for d in documentos:
        partes.append(f"\n[{d['id']}] {d['data']} | {d['categoria']} | {d['assunto']}\n{d['texto'][:MAX_CARACTERES]}\n")
    cliente = genai.Client()
    for tentativa, espera in enumerate([0] + ESPERAS_SE_OCUPADO):
        if espera:
            print(f"    IA ocupada; esperando {espera} s (tentativa {tentativa + 1})...")
            time.sleep(espera)
        try:
            resposta = cliente.models.generate_content(
                model=MODELO, contents="".join(partes),
                config=types.GenerateContentConfig(system_instruction=INSTRUCOES,
                                                   response_mime_type="application/json", temperature=0))
            return resposta.text
        except Exception as erro:
            if "PerDay" in str(erro) or "per day" in str(erro):
                raise CotaDiariaEsgotada(str(erro)) from None
            ocupada = any(c in str(erro) for c in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            if not ocupada or tentativa == len(ESPERAS_SE_OCUPADO):
                raise


def conferir(resposta, documentos):
    """Confere a resposta da IA e classifica pelos sinais conferidos.
    Devolve (classificação da IA, classificação final, sinais com o resultado da conferência, resumo)."""
    try:
        dados = json.loads(resposta)
    except json.JSONDecodeError:
        return "resposta inválida", "resposta inválida", [], ""
    classe = dados.get("classificacao") if isinstance(dados, dict) else None
    if classe not in CLASSES:
        return str(classe), "resposta inválida", [], ""
    textos = {d["id"]: so_letras(d["texto"]) for d in documentos}
    sinais = []
    for s in dados.get("sinais") or []:
        problema = ""
        trecho = so_letras(s.get("trecho") or "")
        if s.get("tipo") not in TIPOS:
            problema = f"tipo inválido: {s.get('tipo')}"
        elif s.get("documento") not in textos:
            problema = f"documento inexistente: {s.get('documento')}"
        elif len(trecho) < 20 or trecho not in textos[s["documento"]]:
            problema = "o trecho citado não está no documento"
        direcao, forte, _ = TIPOS.get(s.get("tipo"), ("neutro", False, ""))
        sinais.append({**{k: s.get(k) for k in ["tipo", "documento", "trecho", "explicacao"]},
                       "direcao": direcao, "forte": forte, "conferido": problema == "", "problema": problema})
    piora = any(s["conferido"] and s["forte"] and s["direcao"] == "piora" for s in sinais)
    melhora = any(s["conferido"] and s["forte"] and s["direcao"] == "melhora" for s in sinais)
    final = {(True, True): "misto", (True, False): "afundando", (False, True): "reagindo",
             (False, False): "sem sinais claros"}[(piora, melhora)]
    return classe, final, sinais, dados.get("resumo") or ""


def documentos_da_lista(banco, chaves):
    """Os documentos candidatos dos últimos 12 meses, já na ordem de prioridade."""
    return banco.execute(f"""
        WITH docs AS (
            SELECT regexp_replace(CNPJ_Companhia, '[^0-9]', '', 'g') AS chave, Protocolo_Entrega AS protocolo,
                   Versao AS versao, try_cast(Data_Entrega AS DATE) AS data, Categoria AS categoria,
                   coalesce(Assunto, '') AS assunto, Link_Download AS link,
                   CASE WHEN strip_accents(lower(Categoria)) LIKE 'fato relevante%' THEN 0
                        WHEN strip_accents(lower(Categoria)) LIKE 'comunicado ao mercado%' THEN 1
                        WHEN strip_accents(lower(Categoria)) LIKE 'reuniao da administracao%' THEN 2
                        WHEN strip_accents(lower(Categoria)) LIKE 'escrituras e aditamentos%' THEN 3
                   END AS prioridade
            FROM ipe
            QUALIFY row_number() OVER (PARTITION BY Protocolo_Entrega
                                       ORDER BY try_cast(Versao AS INT) DESC NULLS LAST) = 1
        )
        SELECT * FROM docs
        WHERE prioridade IS NOT NULL AND link IS NOT NULL AND chave IN ({",".join("?" * len(chaves))})
          AND data > (SELECT MAX(try_cast(Data_Entrega AS DATE)) FROM ipe) - INTERVAL 12 MONTH
        ORDER BY chave, prioridade, data DESC
    """, list(chaves)).df()


def main():
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    limite = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Defina a chave GEMINI_API_KEY na sessão antes (veja o Uso no topo do arquivo).")
    os.makedirs(PASTA, exist_ok=True)
    banco = duckdb.connect(BANCO)
    lista = banco.sql("SELECT posicao, empresa, cnpj, probabilidade_12m FROM ranking_hoje "
                      "WHERE lista_do_analista ORDER BY posicao").df()
    lista = lista.head(limite) if limite else lista
    lista["chave"] = lista["cnpj"].str.replace(r"[^0-9]", "", regex=True)
    candidatos = documentos_da_lista(banco, lista["chave"])
    banco.execute("CREATE TABLE IF NOT EXISTS respostas_ia (chave VARCHAR, documentos VARCHAR, modelo VARCHAR, "
                  "resposta VARCHAR, lida_em TIMESTAMP)")
    print(f"Agente leitor ({MODELO}, instruções {VERSAO}): {len(lista)} empresas da lista do analista, "
          f"{len(candidatos)} documentos candidatos nos últimos 12 meses.")

    leituras, todos_sinais = [], []
    for empresa in lista.itertuples():
        escolhidos = candidatos[candidatos["chave"] == empresa.chave].head(MAX_DOCUMENTOS)
        documentos = []
        for doc in escolhidos.sort_values("data").to_dict("records"):
            try:
                texto = extrair_texto(baixar(doc))
            except Exception as erro:
                print(f"    não consegui ler o documento {doc['protocolo']}: {str(erro)[:80]}")
                texto = ""
            if texto:
                documentos.append({**doc, "id": f"D{len(documentos) + 1}", "data": str(doc["data"])[:10],
                                   "texto": texto})
        print(f"\n{empresa.posicao:3d}. {empresa.empresa[:50]} (modelo: {100 * empresa.probabilidade_12m:.1f}%)"
              f" - {len(documentos)} documentos lidos de {len(escolhidos)}")
        linha = {"posicao": empresa.posicao, "empresa": empresa.empresa, "cnpj": empresa.cnpj,
                 "probabilidade_12m": empresa.probabilidade_12m, "documentos_encontrados": len(escolhidos),
                 "documentos_lidos": len(documentos), "classificacao_ia": "", "classificacao_final": "",
                 "sinais_piora": 0, "sinais_melhora": 0, "sinais_recusados": 0, "resumo": "",
                 "modelo": f"{MODELO} {VERSAO}",
                 "lida_em": datetime.now()}
        if not documentos:
            linha["classificacao_final"] = "sem documentos para ler"
            leituras.append(linha)
            print("     sem documentos para ler")
            continue

        chave_docs = ",".join(f"{d['protocolo']}_{d['versao']}" for d in documentos)
        guardada = banco.execute("SELECT resposta FROM respostas_ia WHERE chave = ? AND documentos = ? AND modelo = ?",
                                 [empresa.chave, chave_docs, f"{MODELO} {VERSAO}"]).fetchall()
        if guardada:
            resposta = guardada[0][0]
        else:
            try:
                resposta = chamar_ia(empresa.empresa, documentos)
            except CotaDiariaEsgotada:
                print("\n*** A cota diária grátis do Gemini acabou. Ela volta por volta das 5h (horário de Brasília).")
                print("*** Rode de novo depois disso: as empresas já lidas vêm da memória, sem gastar a cota.")
                break
            banco.execute("INSERT INTO respostas_ia VALUES (?, ?, ?, ?, ?)",
                          [empresa.chave, chave_docs, f"{MODELO} {VERSAO}", resposta, datetime.now()])
        classe, final, sinais, resumo = conferir(resposta, documentos)
        datas = {d["id"]: (d["data"], d["categoria"]) for d in documentos}
        for s in sinais:
            data, categoria = datas.get(s["documento"], ("", ""))
            todos_sinais.append({"posicao": empresa.posicao, "empresa": empresa.empresa, "cnpj": empresa.cnpj,
                                 "data_documento": data, "categoria": categoria, **s})
        linha.update(classificacao_ia=classe, classificacao_final=final, resumo=resumo,
                     sinais_piora=sum(s["conferido"] and s["direcao"] == "piora" for s in sinais),
                     sinais_melhora=sum(s["conferido"] and s["direcao"] == "melhora" for s in sinais),
                     sinais_recusados=sum(not s["conferido"] for s in sinais))
        leituras.append(linha)
        aviso = "" if final == classe else f"  (a IA concluiu '{classe}')"
        print(f"     CLASSIFICAÇÃO PELOS SINAIS: {final.upper()}{aviso}")
        print(f"     {resumo}")
        for s in sorted(sinais, key=lambda s: datas.get(s["documento"], ("",))[0]):
            marca = "ok" if s["conferido"] else "RECUSADO"
            forca = "forte" if s["forte"] else "fraco"
            print(f"     [{marca}] {s['direcao']} {forca} | {s['tipo']} | {datas.get(s['documento'], ('?',))[0]}: "
                  f"\"{(s['trecho'] or '')[:150]}\"" + (f"  ({s['problema']})" if s["problema"] else ""))

    tabela = pd.DataFrame(leituras)
    if tabela.empty:
        banco.close()
        raise SystemExit("Nenhuma empresa lida nesta rodada; nada foi gravado.")
    print(f"\n=== Resumo do agente leitor: {len(tabela)} de {len(lista)} empresas lidas ===")
    print(tabela["classificacao_final"].value_counts().to_string())
    print(f"Sinais conferidos: {int(tabela['sinais_piora'].sum() + tabela['sinais_melhora'].sum())}; "
          f"recusados pela conferência: {int(tabela['sinais_recusados'].sum())}")
    sinais_df = pd.DataFrame(todos_sinais, columns=["posicao", "empresa", "cnpj", "data_documento", "categoria",
                                                    "tipo", "direcao", "forte", "documento", "trecho",
                                                    "explicacao", "conferido", "problema"])
    banco.register("leituras_df", tabela)
    banco.register("sinais_df", sinais_df)
    banco.execute("CREATE OR REPLACE TABLE leituras AS SELECT * FROM leituras_df")
    banco.execute("CREATE OR REPLACE TABLE sinais AS SELECT * FROM sinais_df")
    banco.close()
    tabela.to_csv(CSV, sep=";", decimal=",", index=False, encoding="utf-8-sig")
    print(f"\nTabelas leituras e sinais salvas em {BANCO} e planilha em {CSV}")


if __name__ == "__main__":
    main()