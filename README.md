# Risco de quebra B3

Modelo de machine learning que estima, só com os balanços públicos de cada data, a chance de uma companhia
aberta brasileira entrar em recuperação judicial ou falir nos 12 meses seguintes.

> Projeto de estudo. Nada aqui é recomendação de investimento.

## Regras do projeto

1. **Só fonte oficial vira número:** cadastro e balanços da CVM, preços da B3.
2. **Nada de olhar o futuro:** cada exemplo usa só o que estava público na data; o modelo é treinado no
   passado e testado em anos que ele nunca viu.
3. **O modelo sugere, o código confere, o analista decide:** cada previsão vem com o motivo.

Os balanços point-in-time, os preços e os indicadores vêm do banco do projeto
[fundamentos-b3](https://github.com/nunes144/fundamentos-b3), lido só para leitura (a pasta fica ao lado desta).

## Planejamento

| Fase | Conteúdo | Situação |
|---|---|---|
| 1 | Onde estão as quebras: explorar as fontes oficiais da CVM | em andamento |
| 2 | A lista de quebras com datas, conferida com casos conhecidos | |
| 3 | Os exemplos: indicadores de cada empresa a cada trimestre e a resposta (quebrou em 12 meses?) | |
| 4 | Explorar: as empresas que quebraram eram diferentes antes? | |
| 5 | Primeiro modelo: regressão logística, treino no passado e teste no futuro | |
| 6 | Modelo melhor e explicação de cada previsão | |
| 7 | Resultados: casos reais e ranking de risco de hoje | |