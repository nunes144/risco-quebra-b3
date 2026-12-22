# risco-quebra-b3

Modelo de machine learning que estima, para cada empresa da B3, a chance de ela entrar em crise grave nos
próximos 12 meses (recuperação judicial, recuperação extrajudicial, falência ou Chapter 11), e agentes de IA
que leem os documentos das empresas mais arriscadas e escrevem uma ficha de análise para cada uma.

Princípio do projeto: **o modelo aponta onde olhar, os agentes leem e explicam, o código confere, o analista
decide.** Só fontes oficiais viram números, e nenhuma previsão usa informação que ainda não era pública na data
(sem "olhar o futuro").

## Fontes

- **CVM, dados abertos:** cadastro de companhias abertas, formulário cadastral (FCA) e documentos
  eventuais (IPE: fatos relevantes, comunicados e documentos de recuperação judicial), de 2010 a 2026.
- **fundamentos-b3** (projeto anterior, lido só para leitura em `../fundamentos-b3/data/fundamentos.duckdb`):
  balanços com a data em que foram divulgados, preços, valor de mercado e indicadores no tempo.

## Como rodar

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install duckdb pandas scikit-learn matplotlib google-genai pypdf
python src/explorar_quebras.py
python src/explorar_fatos_relevantes.py
python src/montar_quebras.py
python src/montar_exemplos.py
python src/explorar_exemplos.py
python src/modelo_logistico.py
python src/modelo_arvores.py
python src/ranking_hoje.py
```

Os agentes usam a API do Gemini. A chave fica só na sessão do terminal, sem aparecer na tela nem ir para arquivos:

```powershell
$s = Read-Host "Cole sua chave" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $s).Password
python src/agente_leitor.py
python src/agente_analista.py
```

A cada trimestre, depois de atualizar o fundamentos-b3, um único comando refaz tudo na ordem certa (dados da CVM,
crises, fotos, ranking e, com a chave definida, os agentes). Cada passo grava um registro em `outputs/execucao/`:

```powershell
python src/rodar_trimestre.py                 # tudo
python src/rodar_trimestre.py --sem-agentes   # só dados e ranking
python src/rodar_trimestre.py --so-agentes    # só os agentes (ex.: no dia seguinte, quando a cota grátis voltar)
```

Os dados ficam em `data/` e as saídas em `outputs/`. As duas pastas não vão para o GitHub.

## Fases

| Fase | O que faz | Script | Situação |
|---|---|---|---|
| 1 | Explora as fontes da CVM (cadastro e FCA) | `explorar_quebras.py`, `explorar_fatos_relevantes.py` | feita |
| 2 | Monta a tabela de crises, com a data de início de cada uma | `montar_quebras.py` | feita |
| 3 | Monta os exemplos: uma foto por empresa a cada trimestre, com a resposta | `montar_exemplos.py` | feita |
| 4 | Explora quais variáveis separam quem quebrou de quem não quebrou | `explorar_exemplos.py` | feita |
| 5 | Regressão logística, treinada até 2019 e testada de 2020 em diante | `modelo_logistico.py` | feita |
| 6 | Árvores de decisão (gradient boosting), explicações e crises perdidas | `modelo_arvores.py` | feita |
| 7 | Modelo final e ranking de risco de hoje | `ranking_hoje.py` | feita |
| 8 | Agentes de IA: leitor dos documentos e analista que escreve as fichas | `agente_leitor.py`, `agente_analista.py` | feita |
| - | Atualização do trimestre, com todos os passos na ordem | `rodar_trimestre.py` | feita |

## Fases 1 e 2: a tabela de crises

Uma empresa só entra se a crise tiver **confirmação oficial**: documentos da própria categoria de recuperação
judicial na CVM, situação no cadastro, nome com "em recuperação judicial", FCA, aviso da própria companhia
(não de controlada ou coligada) ou a lista manual de Chapter 11 (Gol e Azul). A data de início vem do
primeiro aviso "forte" (pedido, ajuizamento, deferimento, homologação de recuperação extrajudicial, decretação
de falência). Um episódio só termina depois de 18 meses sem documentos; uma nova crise exige um novo aviso forte.

Resultado: 129 episódios em 116 empresas com balanço, 108 com data de início conhecida a partir de 2011.
A conferência contra o cadastro da CVM bateu em todas as empresas marcadas como em recuperação ou falidas.

## Fase 3: os exemplos

A cada fim de trimestre, uma "foto" de cada empresa com 23 variáveis calculadas só com o que já era público:
tamanho, endividamento, caixa, patrimônio, lucro, margens, liquidez, valor de mercado sobre dívida, liquidez
da ação, retorno, volatilidade, queda desde o pico e crescimento de receita e dívida.
A resposta (`quebra_12m`) é 1 se a crise começou nos 12 meses seguintes.

Ficam fora: instituições financeiras, empresas já em crise, crises com data aproximada, liquidações, empresas
com alerta de dados no fundamentos-b3 e números impossíveis (ativo ou valor de mercado abaixo de R$ 1 milhão,
ou valor de mercado acima de 20 vezes o ativo). O nome atual da empresa nunca vira variável, porque a CVM o
atualiza para trás ("em recuperação judicial" aparece em fotos antigas).

Resultado: 12.928 fotos com resposta completa, 166 com quebra, em 43 empresas.

## Fases 4 a 6: os modelos e a validação

A validação é no tempo: tudo é aprendido com as fotos até 2019 e testado de 2020 em diante (23 crises).
A medida principal é a **captura**: a cada trimestre o analista olha os 10% de maior risco; que parte das
crises apareceu nessa lista em algum dos 4 trimestres antes do pedido?

| Ordenação (teste, 2020+) | AUC | Precisão média | Crises avisadas |
|---|---|---|---|
| Regressão logística | 0,890 | 0,151 | 15 de 23 |
| Gradient boosting | 0,878 | 0,113 | 18 de 23 |
| **Média das posições dos dois** | **0,900** | 0,143 | **18 de 23** |
| Só a queda da ação desde o pico | 0,851 | 0,076 | 18 de 23 |

A precisão média ao acaso seria 0,012. A regressão é a mais bem calibrada (quando diz 5%, quebram uns 5%);
as árvores exageram os riscos altos e subestimam os médios. Por isso o produto final usa a **média dos dois
para ordenar** e a **regressão para a probabilidade**.

As variáveis que mais pesam: prejuízo sobre o ativo, volatilidade da ação, patrimônio fino, valor de mercado
pequeno perto da dívida e liquidez corrente baixa.

## Fase 7: o ranking de hoje

Os dois modelos são retreinados com todas as fotos que já têm resposta completa. O ranking usa a foto do último
fim de trimestre e mostra posição, probabilidade em 12 meses, posição no trimestre anterior e as três
variáveis que mais somam risco. Empresas já em crise (cadastro da CVM ou episódio ainda aberto) ficam fora.
Saídas: tabela `ranking_hoje` em `data/risco.duckdb` e `outputs/ranking_hoje.csv`.

Primeira previsão real: a Aeris pediu recuperação extrajudicial em 04/11/2026, depois da foto de 30/09/2026.
Nessa foto, sem saber de nada, o modelo a colocava em 13º lugar entre 235 empresas, dentro da lista do analista.

## Fase 8: os agentes de IA

O modelo só vê números. Muitos sinais de crise aparecem antes em texto, nos documentos que as empresas mandam à
CVM. Dois agentes trabalham sobre as empresas da lista do analista (os 10% de maior risco):

**Agente leitor** (`agente_leitor.py`). Para cada empresa, o código escolhe até 8 documentos dos últimos 12 meses
(fatos relevantes, comunicados, atas do conselho, aditamentos de debêntures), baixa os PDFs da CVM e extrai o
texto. A IA lista os sinais que encontra, cada um com o trecho copiado do documento. Depois:
- o código confere se cada trecho existe mesmo no documento citado; o que for inventado é recusado;
- o código classifica a empresa, e não a IA: cada tipo de sinal tem direção e força fixas (renegociação forçada,
  waiver ou atraso de balanço são piora forte; aumento de capital ou venda de ativo concluída são melhora forte;
  troca de diretoria ou grupamento de ações são fracos). Só piora forte = "afundando"; só melhora forte =
  "reagindo"; os dois = "misto"; nenhum = "sem sinais claros";
- a IA não recebe a probabilidade do modelo, para ler os documentos sem ser influenciada.

**Agente analista** (`agente_analista.py`). Junta o modelo, o tamanho da empresa e a leitura num pacote e pede à
IA uma ficha por empresa: por que está na lista, o que os documentos mostram (pesando o tamanho dos valores frente
ao tamanho da empresa), pontos de atenção e o que acompanhar. A prioridade (alta, média ou baixa) vem de regras
fixas; a IA só dá uma opinião ("concordo", "subiria" ou "desceria"). O código confere se cada número escrito na
ficha aparece nos dados que a IA recebeu.

Resultado em dezembro de 2026, para as 23 empresas da lista:
- leitor: 61 sinais conferidos e nenhum trecho recusado; 5 empresas "afundando", 3 "misto", 12 "reagindo" e
  3 "sem sinais claros". Uma delas, com só 4,9% de probabilidade no modelo, tinha renegociações seguidas com os
  bancos e balanço fora do prazo: é o tipo de informação que os números ainda não mostravam;
- analista: 6 empresas de prioridade alta, 3 de média e 14 de baixa. Em 6 a IA sugeriu subir a prioridade, por
  fatos que as regras não pesam (obrigações novas, prejuízo grande no trimestre). 19 das 23 fichas passaram na
  conferência dos números; as outras 4 eram números arredondados ou reescritos, não inventados.

Saídas: tabelas `leituras`, `sinais` e `fichas`, `outputs/leituras_agente.csv` e `outputs/relatorio_analista.md`.
As respostas da IA ficam guardadas: rodar de novo com os mesmos dados não chama a IA de novo.

## Limitações

- Só entram empresas com ação negociada e balanço no fundamentos-b3; muitas crises de empresas sem ação
  negociada ficaram de fora.
- Fraude não aparece no balanço: a Americanas tinha risco perto de zero antes da crise.
- Crises rápidas, em que o balanço ainda parece saudável, só aparecem na queda da ação (Ambipar, Toky).
- O teste tem 23 crises, então um ou dois casos mudam bastante as medidas.
- Os agentes não podem ser testados no passado: a IA foi treinada com notícias e já sabe quais empresas quebraram.
  A avaliação honesta é daqui para frente, conferindo as fichas de hoje com o que acontecer nos próximos 12 meses.
- A IA não responde exatamente igual toda vez: um sinal pode aparecer numa leitura e sumir na outra. A conferência
  garante que o que aparece é verdadeiro, não que tudo o que é verdadeiro aparece.
- A conferência dos números é rígida de propósito: um número arredondado vira "conferir", mesmo estando certo.
- O plano gratuito do Gemini permite poucos pedidos por dia; a lista de um trimestre pode levar dois dias.
- A probabilidade é uma estimativa para o grupo, não uma certeza sobre cada empresa. Não é recomendação de
  investimento.