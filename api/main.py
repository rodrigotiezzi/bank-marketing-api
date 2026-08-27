"""
API de predição - Bank Marketing

Carrega o modelo treinado (model/bank_marketing_model.pkl) e expõe um
endpoint HTTP que recebe os dados de um novo cliente e retorna a previsão
de adesão a um depósito a prazo (variável 'y').

Execução local:
    uvicorn api.main:app --reload --port 8000

Documentação interativa (Swagger):
    http://127.0.0.1:8000/docs
"""

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "bank_marketing_model.pkl"

app = FastAPI(
    title="Bank Marketing Prediction API",
    description="API para prever se um cliente irá aderir a um depósito a prazo "
                 "bancário, com base em dados de campanhas de marketing.",
    version="1.0.0",
)

# -----------------------------------------------------------------------
# Carregamento do modelo (uma única vez, na inicialização da API)
# -----------------------------------------------------------------------
_artifact = None


def get_artifact():
    global _artifact
    if _artifact is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Arquivo do modelo não encontrado em {MODEL_PATH}. "
                "Execute 'python train_model.py' antes de iniciar a API."
            )
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


# -----------------------------------------------------------------------
# Schema de entrada (validação automática via Pydantic)
# -----------------------------------------------------------------------
class ClienteInput(BaseModel):
    age: int = Field(..., ge=17, le=100, description="Idade do cliente", examples=[41])
    job: Literal[
        "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
        "retired", "self-employed", "services", "student", "technician",
        "unemployed", "unknown",
    ] = Field(..., description="Profissão do cliente", examples=["technician"])
    marital: Literal["married", "single", "divorced", "unknown"] = Field(
        ..., description="Estado civil", examples=["married"]
    )
    education: Literal[
        "basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
        "professional.course", "university.degree", "unknown",
    ] = Field(..., description="Nível de escolaridade", examples=["university.degree"])
    default: Literal["yes", "no", "unknown"] = Field(
        ..., description="Possui crédito em situação de inadimplência?", examples=["no"]
    )
    housing: Literal["yes", "no", "unknown"] = Field(
        ..., description="Possui financiamento imobiliário?", examples=["yes"]
    )
    loan: Literal["yes", "no", "unknown"] = Field(
        ..., description="Possui empréstimo pessoal?", examples=["no"]
    )
    contact: Literal["cellular", "telephone"] = Field(
        ..., description="Tipo de contato utilizado", examples=["cellular"]
    )
    month: Literal[
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec",
    ] = Field(..., description="Mês do último contato", examples=["may"])
    day_of_week: Literal["mon", "tue", "wed", "thu", "fri"] = Field(
        ..., description="Dia da semana do último contato", examples=["thu"]
    )
    campaign: int = Field(
        ..., ge=1, le=60,
        description="Número de contatos realizados durante esta campanha (inclui o atual)",
        examples=[2],
    )
    pdays: int = Field(
        ..., ge=0, le=999,
        description="Dias desde o último contato de uma campanha anterior (999 = nunca contatado)",
        examples=[999],
    )
    previous: int = Field(
        ..., ge=0, le=30,
        description="Número de contatos realizados antes desta campanha",
        examples=[0],
    )
    poutcome: Literal["failure", "nonexistent", "success"] = Field(
        ..., description="Resultado da campanha de marketing anterior", examples=["nonexistent"]
    )
    emp_var_rate: float = Field(
        ..., alias="emp.var.rate", description="Taxa de variação do emprego (indicador macroeconômico trimestral)",
        examples=[1.1],
    )
    cons_price_idx: float = Field(
        ..., alias="cons.price.idx", description="Índice de preços ao consumidor (mensal)",
        examples=[93.994],
    )
    cons_conf_idx: float = Field(
        ..., alias="cons.conf.idx", description="Índice de confiança do consumidor (mensal)",
        examples=[-36.4],
    )
    euribor3m: float = Field(
        ..., description="Taxa Euribor de 3 meses (diária)", examples=[4.857]
    )
    nr_employed: float = Field(
        ..., alias="nr.employed", description="Número de empregados (indicador trimestral)",
        examples=[5191.0],
    )

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "example": {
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
                "nr.employed": 5191.0,
            }
        },
    }


class PredictionOutput(BaseModel):
    prediction: Literal["yes", "no"]
    probability_yes: float
    probability_no: float


# -----------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "message": "Bank Marketing Prediction API está no ar.",
        "docs": "/docs",
        "predict_endpoint": "/predict (POST)",
    }


@app.get("/health")
def health():
    try:
        get_artifact()
        return {"status": "ok", "model_loaded": True}
    except Exception as e:
        return {"status": "error", "model_loaded": False, "detail": str(e)}


@app.post("/predict", response_model=PredictionOutput)
def predict(cliente: ClienteInput):
    try:
        artifact = get_artifact()
        pipeline = artifact["pipeline"]
        feature_order = artifact["feature_order"]

        data = cliente.model_dump(by_alias=True)
        df = pd.DataFrame([data])[feature_order]

        proba = pipeline.predict_proba(df)[0]
        pred = pipeline.predict(df)[0]

        return PredictionOutput(
            prediction="yes" if pred == 1 else "no",
            probability_yes=round(float(proba[1]), 4),
            probability_no=round(float(proba[0]), 4),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erro ao processar predição: {e}")
