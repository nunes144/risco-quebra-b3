"""Roda o projeto inteiro na ordem certa, para atualizar o ranking e as fichas a cada trimestre.

Ordem:
  1. dados da CVM: cadastro e formulário cadastral (explorar_quebras.py) e documentos (explorar_fatos_relevantes.py);
  2. tabela de crises (montar_quebras.py) e fotos trimestrais das empresas (montar_exemplos.py);
  3. modelo final e ranking de hoje (ranking_hoje.py);
  4. agentes de IA: leitor (agente_leitor.py) e analista (agente_analista.py), só se a chave estiver definida.
A avaliação dos modelos (Fases 4 a 6) não precisa ser refeita a cada trimestre: o ranking retreina os modelos
sozinho. Para refazê-la também, use --com-avaliacao.

Antes de começar, confere se o banco do fundamentos-b3 é recente. Ele é a fonte dos balanços e preços e tem que
ser atualizado ANTES, no projeto dele (este script avisa, mas não o atualiza).

Cada passo grava tudo o que escreveu em outputs/execucao/<data e hora>/<passo>.txt. Na tela aparece só o andamento.
Se um passo der erro, o script para ali e mostra o fim do registro. Se a cota diária do Gemini acabar, ele para e
explica como continuar no dia seguinte só com os agentes (--so-agentes); o que já foi lido fica guardado.

Uso (de dentro da pasta risco-quebra-b3, com o .venv ativo):
    python src/rodar_trimestre.py                  (tudo; os agentes só rodam com a chave definida)
    python src/rodar_trimestre.py --sem-agentes    (só dados e ranking)
    python src/rodar_trimestre.py --so-agentes     (só os agentes, ex.: no dia seguinte, depois da cota voltar)
    python src/rodar_trimestre.py --com-avaliacao  (refaz também a exploração e a avaliação dos modelos)
Para os agentes, defina a chave antes, na mesma janela:
    $s = Read-Host "Cole sua chave" -AsSecureString
    $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $s).Password
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

FUNDAMENTOS = "../fundamentos-b3/data/fundamentos.duckdb"
DIAS_DESATUALIZADO = 45
PASTA_REGISTROS = "outputs/execucao"
DADOS = [("explorar_quebras.py", "cadastro e formulário cadastral da CVM"),
         ("explorar_fatos_relevantes.py", "documentos da CVM (IPE)"),
         ("montar_quebras.py", "tabela de crises"),
         ("montar_exemplos.py", "fotos trimestrais das empresas")]
AVALIACAO = [("explorar_exemplos.py", "exploração das variáveis (Fase 4)"),
             ("modelo_logistico.py", "avaliação da regressão (Fase 5)"),
             ("modelo_arvores.py", "avaliação das árvores (Fase 6)")]
RANKING = [("ranking_hoje.py", "modelo final e ranking de hoje")]
AGENTES = [("agente_leitor.py", "agente leitor (lê os documentos)"),
           ("agente_analista.py", "agente analista (escreve as fichas)")]


def rodar(script, descricao, pasta):
    """Roda um passo com o mesmo Python deste script e grava a saída num arquivo. Devolve (deu certo?, saída)."""
    registro = os.path.join(pasta, script.replace(".py", ".txt"))
    print(f"  {descricao:42s} ", end="", flush=True)
    inicio = time.time()
    ambiente = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    with open(registro, "w", encoding="utf-8") as arquivo:
        processo = subprocess.run([sys.executable, os.path.join("src", script)], stdout=arquivo,
                                  stderr=subprocess.STDOUT, env=ambiente)
    with open(registro, encoding="utf-8", errors="replace") as arquivo:
        saida = arquivo.read()
    print(f"{'ok' if processo.returncode == 0 else 'ERRO'} ({(time.time() - inicio) / 60:.1f} min)")
    return processo.returncode == 0, saida


def bloco(saida, comeco):
    """As linhas de um bloco da saída, do título que começa com `comeco` até o próximo título '==='."""
    linhas, dentro = [], False
    for linha in saida.splitlines():
        if linha.startswith(comeco):
            dentro = True
        elif dentro and linha.startswith("==="):
            break
        if dentro and linha.strip():
            linhas.append(linha)
    return linhas


def main():
    opcoes = argparse.ArgumentParser(description="Atualiza o ranking e as fichas do trimestre.")
    opcoes.add_argument("--sem-agentes", action="store_true", help="só dados e ranking")
    opcoes.add_argument("--so-agentes", action="store_true", help="só os agentes de IA")
    opcoes.add_argument("--com-avaliacao", action="store_true", help="refaz também a avaliação dos modelos")
    args = opcoes.parse_args()
    if not os.path.exists("src/ranking_hoje.py"):
        raise SystemExit("Rode de dentro da pasta risco-quebra-b3: python src/rodar_trimestre.py")
    if args.sem_agentes and args.so_agentes:
        raise SystemExit("Use --sem-agentes ou --so-agentes, não os dois.")

    avisos = []
    if not args.so_agentes:
        if not os.path.exists(FUNDAMENTOS):
            raise SystemExit(f"Não achei {FUNDAMENTOS}. A pasta fundamentos-b3 tem que estar ao lado desta.")
        dias = (time.time() - os.path.getmtime(FUNDAMENTOS)) / 86400
        if dias > DIAS_DESATUALIZADO:
            avisos.append(f"O banco do fundamentos-b3 foi atualizado há {dias:.0f} dias. Se saiu balanço ou passou um "
                          "trimestre, atualize o fundamentos-b3 antes (no projeto dele) e rode este script de novo.")

    passos = []
    if not args.so_agentes:
        passos += DADOS + (AVALIACAO if args.com_avaliacao else []) + RANKING
    if not args.sem_agentes:
        if os.environ.get("GEMINI_API_KEY"):
            passos += AGENTES
        else:
            avisos.append("A chave GEMINI_API_KEY não está definida nesta janela: os agentes de IA não rodaram.")
    if not passos:
        raise SystemExit("Nada para rodar: defina a chave para rodar os agentes (veja o Uso no topo do arquivo).")

    pasta = os.path.join(PASTA_REGISTROS, f"{datetime.now():%Y-%m-%d_%H%M}")
    os.makedirs(pasta, exist_ok=True)
    print(f"Atualização do trimestre: {len(passos)} passos. Registros em {pasta}")
    print("(alguns passos levam minutos; para acompanhar, abra o registro do passo em outro terminal com\n"
          f" Get-Content {pasta}\\<passo>.txt -Wait -Encoding UTF8)\n")
    for aviso in avisos:
        print(f"  AVISO: {aviso}")
    if avisos:
        print()

    inicio, saidas = time.time(), {}
    for script, descricao in passos:
        certo, saidas[script] = rodar(script, descricao, pasta)
        if not certo:
            print(f"\nO passo {script} deu erro. Fim do registro:\n")
            print("\n".join("    " + linha for linha in saidas[script].splitlines()[-15:]))
            print(f"\nRegistro completo: {os.path.join(pasta, script.replace('.py', '.txt'))}")
            continuar = " --so-agentes" if script in dict(AGENTES) else ""
            print(f"Depois de corrigir, rode de novo: python src/rodar_trimestre.py{continuar}")
            raise SystemExit(1)
        if "cota diária" in saidas[script]:
            print("\nA cota diária grátis do Gemini acabou no meio dos agentes. O que já foi lido ficou guardado.")
            print("Depois das 5h (horário de Brasília), com a chave definida, continue com:")
            print("    python src/rodar_trimestre.py --so-agentes")
            raise SystemExit(0)

    print(f"\nTudo pronto em {(time.time() - inicio) / 60:.1f} minutos.")
    if "ranking_hoje.py" in saidas:
        for linha in bloco(saidas["ranking_hoje.py"], "=== 2."):
            print(linha)
    if "agente_analista.py" in saidas:
        print("\nEmpresas de prioridade alta:")
        for linha in saidas["agente_analista.py"].splitlines():
            if linha.strip().startswith("alta"):
                print(linha)
    print("\nResultados: outputs/ranking_hoje.csv (abre no Excel)"
          + (" e outputs/relatorio_analista.md (no VS Code, Ctrl+Shift+V)" if "agente_analista.py" in saidas else ""))
    for aviso in avisos:
        print(f"AVISO: {aviso}")


if __name__ == "__main__":
    main()