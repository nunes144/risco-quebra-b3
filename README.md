# Risco de quebra B3

Modelo de machine learning que estima, só com os balanços públicos de cada data, a chance de uma companhia
aberta brasileira entrar em recuperação judicial ou falir nos 12 meses seguintes.

> Projeto de estudo. Nada aqui é recomendação de investimento.

## Regras do projeto

1. **Só fonte oficial vira número:** cadastro, formulários e avisos da CVM, preços da B3.
2. **Nada de olhar o futuro:** cada exemplo usa só o que estava público na data; o modelo é treinado no
   passado e testado em anos que ele nunca viu.
3. **O modelo sugere, o código confere, o analista decide:** cada previsão vem com o motivo.

Os balanços point-in-time, os preços e os indicadores vêm do banco do projeto
[fundamentos-b3](https://github.com/nunes144/fundamentos-b3), lido só para leitura (a pasta fica ao lado desta).

## Planejamento

| Fase | Conteúdo | Situação |
|---|---|---|
| 1 | Onde estão as quebras: explorar as fontes oficiais da CVM | feita |
| 2 | A lista de quebras com datas, conferida com casos conhecidos | feita |
| 3 | Os exemplos: indicadores de cada empresa a cada trimestre e a resposta (quebrou em 12 meses?) | |
| 4 | Explorar: as empresas que quebraram eram diferentes antes? | |
| 5 | Primeiro modelo: regressão logística, treino no passado e teste no futuro | |
| 6 | Modelo melhor e explicação de cada previsão | |
| 7 | Resultados: casos reais e ranking de risco de hoje | |

## Fases 1 e 2: a lista de quebras

"Quebra" é o início de um episódio de crise grave: pedido de recuperação judicial, recuperação
extrajudicial, falência ou Chapter 11 (a recuperação judicial dos EUA).

O que cada fonte oficial mostrou:

- **Cadastro da CVM:** tem a data certa, mas só da situação de hoje. Quem já saiu da recuperação some.
- **Formulário cadastral (FCA):** a empresa nem sempre atualiza (a Light seguiu "Fase Operacional" durante a
  recuperação de 2023) e a data às vezes é absurda (Oi "desde 1980").
- **Nome da empresa nos balanços:** a CVM aplica o nome atual a todos os documentos antigos (Light
  "em recuperação judicial" já em 2011). Usar o nome seria olhar o futuro, então ele nunca entra no modelo.
- **Avisos à CVM (base IPE, 2010 em diante):** têm a data exata do pedido. Mas muitos só acompanham uma
  crise já em curso (relatórios, aditamentos) e outros falam da crise de outra empresa (a Vale sobre a
  Samarco, a Embraer sobre clientes, a Natura sobre a Avon).

A regra (`src/montar_quebras.py`):

1. Um aviso só conta se a própria empresa tiver uma confirmação oficial de crise: documento numa categoria
   da CVM própria de empresas em recuperação, cadastro, nome, FCA, aviso sobre "a recuperação da
   Companhia" ou Chapter 11 conferido à mão (Gol e Azul).
2. Um episódio começa no primeiro aviso de pedido, ajuizamento ou deferimento; enquanto a empresa segue
   falando do assunto, sem 18 meses de silêncio, é a mesma crise (a Oi de 2016 a 2026 é uma só).
3. Uma crise nova só começa com um novo pedido depois do silêncio (OSX em 2013 e 2024; Casas Bahia em
   2024 e 2026).

Resultado: **129 episódios em 116 empresas com balanços, 108 deles com data conhecida de 2011 em diante**.
Todas as 71 empresas que o cadastro dá como em recuperação ou falidas caem dentro de um episódio.
Holdings sem operação em liquidação ficam marcadas à parte, para não contarem como quebra.