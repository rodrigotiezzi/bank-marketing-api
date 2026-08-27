"""
Treinamento de modelo de classificação - Bank Marketing Dataset (UCI)

Objetivo: prever se um cliente irá aderir (yes/no) a um depósito a prazo
após uma campanha de marketing bancário por telefone.

Dataset original: UCI Machine Learning Repository - Bank Marketing
https://archive.ics.uci.edu/dataset/222/bank+marketing
(arquivo utilizado: bank-additional.csv, 4.119 registros, 20 atributos)

Execução:
    python train_model.py
"""

import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

DATA_PATH = Path("data/bank-additional.csv")
MODEL_PATH = Path("model/bank_marketing_model.pkl")

# -----------------------------------------------------------------------
# 1. Carregar os dados
# -----------------------------------------------------------------------
print("Carregando dataset...")
df = pd.read_csv(DATA_PATH, sep=";")
print(f"Dataset carregado: {df.shape[0]} linhas, {df.shape[1]} colunas")

# -----------------------------------------------------------------------
# 2. Preparação dos dados
# -----------------------------------------------------------------------
# A coluna 'duration' (duração da última ligação, em segundos) é conhecida
# apenas DEPOIS que a ligação termina. Segundo a documentação oficial do
# dataset, ela não deve ser usada em um modelo preditivo realista, pois
# vaza informação do resultado (se duration=0, y é sempre 'no').
# Por isso, ela é removida para que o modelo seja utilizável em um cenário
# real, prevendo ANTES da ligação ser feita.
df = df.drop(columns=["duration"])

TARGET = "y"
y = df[TARGET].map({"yes": 1, "no": 0})
X = df.drop(columns=[TARGET])

categorical_cols = X.select_dtypes(include=["object", "str"]).columns.tolist()
numeric_cols = [c for c in X.columns if c not in categorical_cols]

print(f"Colunas numéricas ({len(numeric_cols)}): {numeric_cols}")
print(f"Colunas categóricas ({len(categorical_cols)}): {categorical_cols}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------------------------------------------------
# 3. Pipeline de pré-processamento + modelo
# -----------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=3,
    class_weight="balanced",  # dataset desbalanceado (~89% 'no' / 11% 'yes')
    random_state=42,
    n_jobs=-1,
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", model),
])

# -----------------------------------------------------------------------
# 4. Treinamento
# -----------------------------------------------------------------------
print("\nTreinando modelo (RandomForestClassifier)...")
pipeline.fit(X_train, y_train)

# -----------------------------------------------------------------------
# 5. Avaliação
# -----------------------------------------------------------------------
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

print("\n=== Métricas no conjunto de teste ===")
print(f"Acurácia : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precisão : {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1-score : {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC  : {roc_auc_score(y_test, y_proba):.4f}")

print("\n=== Relatório de classificação ===")
print(classification_report(y_test, y_pred, target_names=["no", "yes"]))

print("=== Matriz de confusão ===")
print(confusion_matrix(y_test, y_pred))

# -----------------------------------------------------------------------
# 6. Salvar modelo treinado
# -----------------------------------------------------------------------
MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(
    {
        "pipeline": pipeline,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "feature_order": X.columns.tolist(),
    },
    MODEL_PATH,
)
print(f"\nModelo salvo em: {MODEL_PATH.resolve()}")
