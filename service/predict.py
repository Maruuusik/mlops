"""Модели предсказания стоимости квартиры.

Каждая модель — функция, которая принимает матрицу признаков X
(список строк в порядке FEATURES) и возвращает последовательность цен.

`lin_reg` загружает модель из MLflow Model Registry (алиас `champion`), т.е. в
сервис всегда попадает та версия, которую `train.py` признал лучшей.
Чтобы добавить новую модель, достаточно объявить функцию и зарегистрировать
её в MODELS — она сразу станет доступна через `--model` и `MODEL_NAME`.
"""

import os
from functools import lru_cache

FEATURES = (
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
)

BASELINE_PRICE = 10_000_000
MODEL_NAME = "LinReg"
MODEL_ALIAS = "champion"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TRACKING_URI = f"sqlite:///{os.path.join(PROJECT_ROOT, 'mlflow.db')}"


def baseline_const(X):
    """Константный прогноз — точка отсчёта для сравнения с ML-моделью."""
    return [BASELINE_PRICE for _ in X]


@lru_cache(maxsize=1)
def load_champion():
    """Загружает из MLflow Registry версию модели с алиасом champion (один раз)."""
    import mlflow
    import mlflow.sklearn

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    try:
        return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    except Exception as exc:  # noqa: BLE001 — любую ошибку Registry превращаем в понятную
        raise RuntimeError(
            f"Не удалось загрузить модель {MODEL_NAME}@{MODEL_ALIAS} из MLflow Registry "
            f"({tracking_uri}): {exc}. Сначала обучите модель: python train.py"
        ) from exc


def lin_reg(X):
    """Прогноз обученной моделью (LinearRegression / Ridge / RandomForest из train.py)."""
    import pandas as pd

    model = load_champion()
    frame = pd.DataFrame(
        [[float(value) for value in row] for row in X],
        columns=list(FEATURES),
        dtype="float64",
    )
    return model.predict(frame)


MODELS = {
    "baseline_const": baseline_const,
    "lin_reg": lin_reg,
}


def predict(model_name, X):
    return MODELS[model_name](X)
