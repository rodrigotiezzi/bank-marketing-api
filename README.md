# Bank Marketing — Predição de Adesão a Depósito a Prazo

API de Machine Learning que prevê se um cliente irá aderir (`yes`/`no`) a um
depósito a prazo bancário, com base em dados de uma campanha de marketing
telefônico.

## Como executar este projeto

Há duas formas de rodar o projeto, ambas **totalmente locais** (nenhuma etapa
de deploy ou hospedagem online):

- **Google Colab** (recomendado para demonstração rápida): abra
  [`bank_marketing_colab.ipynb`](bank_marketing_colab.ipynb) no Colab e
  execute as células em ordem. O notebook faz todo o pipeline — carga do
  dataset, treino, avaliação, salvamento do modelo e criação da API — e
  testa a API **em processo**, via `TestClient` do FastAPI, sem abrir
  nenhuma porta ou expor nada na internet (sem ngrok, sem deploy).
- **Máquina local** (para rodar a API como um servidor HTTP de verdade, com
  `/docs` no navegador): siga as instruções da seção 5 abaixo.

---

## 1. Descrição do problema

Um banco português realiza campanhas de marketing por telefone oferecendo um
produto de depósito a prazo. O objetivo deste projeto é treinar um modelo de
**classificação binária** capaz de prever, a partir de informações do
cliente e de indicadores macroeconômicos do período, se ele irá **aderir
(`yes`)** ou **não aderir (`no`)** ao produto — permitindo priorizar os
contatos mais promissores em campanhas futuras.

## 2. Dataset utilizado

- **Nome:** Bank Marketing Dataset
- **Fonte:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Arquivo utilizado:** `bank-additional.csv` (versão com 4.119 registros e
  20 atributos, amostra de 10% do dataset completo `bank-additional-full.csv`)
- **Cópia local usada no projeto:** [`data/bank-additional.csv`](data/bank-additional.csv)
  (mirror público em [raw.githubusercontent.com/justmarkham/DAT8](https://raw.githubusercontent.com/justmarkham/DAT8/master/data/bank-additional.csv))

### Variável prevista (target)

- **`y`** — indica se o cliente aderiu ao depósito a prazo (`"yes"` ou `"no"`).
  No treinamento, é convertida para binária (`1` = yes, `0` = no).

### Observação importante sobre a coluna `duration`

O dataset original contém a coluna `duration` (duração da última ligação,
em segundos). Ela **foi removida** do treinamento porque só é conhecida
*depois* que a ligação termina (se `duration = 0`, o resultado é sempre
`no`), o que causaria vazamento de dados (*data leakage*) e tornaria o
modelo inútil para previsões feitas *antes* do contato — cenário real de uso
da API. Essa remoção é recomendada na própria documentação do dataset.

## 3. Estrutura do repositório

```
bank-marketing-api/
├── data/
│   └── bank-additional.csv        # dataset utilizado
├── model/
│   └── bank_marketing_model.pkl   # modelo treinado (pipeline completo)
├── api/
│   ├── __init__.py
│   └── main.py                    # API FastAPI
├── train_model.py                 # script de treinamento
├── requirements.txt
└── README.md
```

## 4. Preparação dos dados e modelo

- **Features numéricas** (`age`, `campaign`, `pdays`, `previous`,
  `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`,
  `nr.employed`): padronizadas com `StandardScaler`.
- **Features categóricas** (`job`, `marital`, `education`, `default`,
  `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`):
  codificadas com `OneHotEncoder`.
- **Modelo:** `RandomForestClassifier` (scikit-learn), com
  `class_weight="balanced"` para lidar com o desbalanceamento das classes
  (~89% `no` / ~11% `yes`).
- Todo o pré-processamento + modelo é encapsulado em um único
  `sklearn.pipeline.Pipeline`, salvo em `model/bank_marketing_model.pkl` via
  `joblib`. Isso garante que a API aplique exatamente as mesmas
  transformações usadas no treino.

### Métricas obtidas (conjunto de teste, 20% dos dados)

| Métrica    | Valor  |
|------------|--------|
| Acurácia   | 0.887  |
| Precisão   | 0.483  |
| Recall     | 0.478  |
| F1-score   | 0.480  |
| ROC AUC    | 0.773  |

> A acurácia é alta em parte pelo desbalanceamento das classes; por isso o
> ROC AUC e o F1-score da classe minoritária (`yes`) são as métricas mais
> relevantes para avaliar o modelo.

## 5. Instruções para execução local

### Pré-requisitos
- Python 3.10+

### Passo a passo

```bash
# 1. Clonar o repositório
git clone <URL_DO_REPOSITORIO>
cd bank-marketing-api

# 2. Criar e ativar um ambiente virtual (recomendado)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Instalar as dependências
pip install -r requirements.txt

# 4. (Opcional) Retreinar o modelo — o repositório já inclui o .pkl treinado
python train_model.py

# 5. Iniciar a API
uvicorn api.main:app --reload --port 8000
```

A API estará disponível em `http://127.0.0.1:8000`.

## 6. Testando a API

### Documentação interativa (Swagger UI)

Com a API rodando, acesse:

```
http://127.0.0.1:8000/docs
```

Lá é possível testar o endpoint `/predict` diretamente pelo navegador.

### Endpoints disponíveis

| Método | Rota        | Descrição                                   |
|--------|-------------|----------------------------------------------|
| GET    | `/`         | Mensagem de status da API                    |
| GET    | `/health`   | Verifica se o modelo foi carregado com sucesso|
| POST   | `/predict`  | Recebe os dados de um cliente e retorna a previsão |

### Exemplo de requisição (`POST /predict`)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 41,
    "job": "technician",
    "marital": "married",
    "education": "university.degree",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "month": "may",
    "day_of_week": "thu",
    "campaign": 2,
    "pdays": 999,
    "previous": 0,
    "poutcome": "nonexistent",
    "emp.var.rate": 1.1,
    "cons.price.idx": 93.994,
    "cons.conf.idx": -36.4,
    "euribor3m": 4.857,
    "nr.employed": 5191.0
  }'
```

### Exemplo de resposta

```json
{
  "prediction": "no",
  "probability_yes": 0.2074,
  "probability_no": 0.7926
}
```

Outro exemplo, com um cliente que teve sucesso em campanha anterior
(`poutcome = "success"`), tende a resultar em previsão `"yes"`:

```json
{
  "prediction": "yes",
  "probability_yes": 0.5908,
  "probability_no": 0.4092
}
```

### Descrição dos campos de entrada

| Campo             | Tipo   | Descrição                                                      |
|--------------------|--------|-----------------------------------------------------------------|
| `age`              | int    | Idade do cliente                                                |
| `job`               | string | Profissão (ex.: `technician`, `student`, `retired`, ...)       |
| `marital`           | string | Estado civil (`married`, `single`, `divorced`, `unknown`)      |
| `education`         | string | Escolaridade (ex.: `university.degree`, `high.school`, ...)    |
| `default`           | string | Possui crédito inadimplente? (`yes`/`no`/`unknown`)             |
| `housing`           | string | Possui financiamento imobiliário? (`yes`/`no`/`unknown`)        |
| `loan`              | string | Possui empréstimo pessoal? (`yes`/`no`/`unknown`)                |
| `contact`           | string | Tipo de contato (`cellular`/`telephone`)                        |
| `month`             | string | Mês do último contato (`jan` a `dec`)                            |
| `day_of_week`       | string | Dia da semana do último contato (`mon` a `fri`)                 |
| `campaign`          | int    | Nº de contatos nesta campanha                                    |
| `pdays`             | int    | Dias desde o último contato anterior (`999` = nunca contatado)  |
| `previous`          | int    | Nº de contatos antes desta campanha                              |
| `poutcome`          | string | Resultado da campanha anterior (`failure`/`nonexistent`/`success`)|
| `emp.var.rate`      | float  | Taxa de variação do emprego (indicador trimestral)               |
| `cons.price.idx`    | float  | Índice de preços ao consumidor                                   |
| `cons.conf.idx`     | float  | Índice de confiança do consumidor                                |
| `euribor3m`         | float  | Taxa Euribor de 3 meses                                          |
| `nr.employed`       | float  | Número de empregados (indicador trimestral)                     |

A API valida automaticamente os campos e valores permitidos (via Pydantic);
requisições com dados inválidos ou faltando campos retornam erro `422` com
o detalhamento do problema.

## 7. Tecnologias utilizadas

- **Python 3**
- **pandas** — manipulação de dados
- **scikit-learn** — pré-processamento e modelo de classificação
- **joblib** — serialização do modelo treinado
- **FastAPI** + **uvicorn** — API HTTP para servir as predições
- **Pydantic** — validação dos dados de entrada
