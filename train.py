"""Обучение модели прогнозирования стоимости квартиры с логированием в MLflow.

Скрипт читает ``features/train_features.csv`` (результат ``dvc repro``), обучает
несколько моделей, логирует параметры, метрики и артефакты в MLflow, регистрирует
лучшую модель в Model Registry и присваивает ей алиас ``champion``.

Примеры::

    python train.py                          # сравнить 3 модели и зарегистрировать лучшую
    python train.py --model ridge --no-register
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # посмотреть эксперименты
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")  # headless-режим: графики сохраняем в файлы, а не показываем

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "price"
FEATURES = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]
EXPERIMENT_NAME = "flat_price"
MODEL_NAME = "LinReg"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data(path: str) -> pd.DataFrame:
    """Читает признаки и приводит булевы колонки к int."""
    df = pd.read_csv(path)
    for col in ("first_floor", "last_floor"):
        if col in df.columns:
            df[col] = df[col].astype(bool).astype(int)
    df = df.dropna(subset=[TARGET, *FEATURES])
    return df


def build_models() -> dict:
    """Три кандидата: линейная регрессия, ridge и случайный лес.

    Целевая переменная логарифмируется (log1p) внутри TransformedTargetRegressor:
    цены распределены с длинным правым хвостом, на логарифмах модель устойчивее.
    """
    return {
        "linear": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def wrap_log_target(model):
    """Оборачивает регрессор в log1p/expm1-преобразование таргета."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Считает MAE, RMSE, R2 и MAPE."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


def evaluate_slices(df_test: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """Считает MAE на срезах: по комнатности и по типу этажа."""
    result = {}
    rooms = np.select(
        [df_test["rooms_1"] == 1, df_test["rooms_2"] == 1, df_test["rooms_3"] == 1],
        ["1", "2", "3plus"],
        default="studio",
    )
    floor_type = np.select(
        [df_test["first_floor"] == 1, df_test["last_floor"] == 1],
        ["first", "last"],
        default="middle",
    )
    for name, keys in (("rooms", rooms), ("floor_type", floor_type)):
        for key in pd.unique(keys):
            mask = keys == key
            result[f"mae_{name}_{key}"] = float(
                mean_absolute_error(df_test[TARGET][mask], y_pred[mask])
            )
    return result


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: str) -> None:
    """Сохраняет scatter «факт vs прогноз»."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=12, alpha=0.6)
    limits = [0, float(max(y_true.max(), y_pred.max()))]
    ax.plot(limits, limits, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Фактическая цена, руб.")
    ax.set_ylabel("Прогноз, руб.")
    ax.set_title("Факт vs прогноз")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def get_coefficients(model, feature_names: list[str]) -> dict:
    """Достаёт коэффициенты линейной модели (для интерпретации и артефакта)."""
    inner = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    estimator = inner.named_steps["model"] if isinstance(inner, Pipeline) else inner
    if not hasattr(estimator, "coef_"):
        if hasattr(estimator, "feature_importances_"):
            return {
                "type": "feature_importances",
                "values": dict(zip(feature_names, estimator.feature_importances_.tolist())),
            }
        return {}
    coefs = np.ravel(estimator.coef_)
    return {
        "type": "coefficients",
        "intercept": float(np.ravel(estimator.intercept_)[0]),
        "values": dict(zip(feature_names, coefs.tolist())),
    }


def train_one(name: str, model, X_train, X_test, y_train, y_test, args, df_test) -> dict:
    """Обучает и логирует одну модель, возвращает метрики."""
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(
            {
                "model": name,
                "n_features": len(FEATURES),
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "target_transform": "log1p",
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            }
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = evaluate(y_test.to_numpy(), y_pred)
        metrics.update(evaluate_slices(df_test, y_pred))
        mlflow.log_metrics(metrics)

        coefs = get_coefficients(model, FEATURES)
        with open("coefficients.json", "w", encoding="utf-8") as f:
            json.dump(coefs, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact("coefficients.json")

        predictions = df_test[[*FEATURES, TARGET]].copy()
        predictions["prediction"] = y_pred
        predictions["abs_error"] = (predictions[TARGET] - predictions["prediction"]).abs()
        predictions.to_csv("test_predictions.csv", index=False, encoding="utf-8-sig")
        mlflow.log_artifact("test_predictions.csv")

        plot_predictions(y_test.to_numpy(), y_pred, "predictions.png")
        mlflow.log_artifact("predictions.png")

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=MODEL_NAME if args.register else None,
            # cloudpickle не требует списка доверенных типов skops (важно для RandomForest)
            serialization_format="cloudpickle",
            pip_requirements=[
                "scikit-learn",
                "pandas",
                "numpy",
            ],
        )
        metrics["run_id"] = run.info.run_id
        print(f"[{name}] MAE={metrics['mae']:.0f} RMSE={metrics['rmse']:.0f} R2={metrics['r2']:.3f}")
        return metrics


def promote(run_id: str, version: str) -> None:
    """Присваивает версии модели алиас champion (на него смотрит сервис)."""
    client = MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    client.set_model_version_tag(MODEL_NAME, version, "run_id", run_id)
    print(f"Алиас champion -> {MODEL_NAME} v{version}")


def get_version_for_run(run_id: str) -> str:
    """Находит номер зарегистрированной версии по id рана."""
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    for version in versions:
        if version.run_id == run_id:
            return version.version
    raise RuntimeError(f"Версия модели для run_id={run_id} не найдена")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение модели цены квартиры")
    parser.add_argument("--features", default="features/train_features.csv",
                        help="путь к CSV с признаками")
    parser.add_argument("--model", default="all", choices=["all", "linear", "ridge", "forest"],
                        help="какую модель обучать (all — сравнить все и взять лучшую)")
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
                        help="URI трекинга MLflow")
    parser.add_argument("--register", dest="register", action="store_true", default=True,
                        help="регистрировать модель в Model Registry")
    parser.add_argument("--no-register", dest="register", action="store_false",
                        help="не регистрировать модель")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_data(args.features)

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    df_test = df.loc[X_test.index, FEATURES + [TARGET]]

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    models = build_models()
    if args.model != "all":
        models = {args.model: models[args.model]}

    results = {}
    for name, model in models.items():
        results[name] = train_one(name, wrap_log_target(model), X_train, X_test,
                                  y_train, y_test, args, df_test)

    best_name = min(results, key=lambda key: results[key]["mae"])
    best = results[best_name]
    print(f"\nЛучшая модель: {best_name} (MAE={best['mae']:.0f}, R2={best['r2']:.3f})")

    if args.register:
        promote(best["run_id"], get_version_for_run(best["run_id"]))

    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "results": results}, f, ensure_ascii=False, indent=2)
    print("Метрики сохранены в metrics.json")


if __name__ == "__main__":
    main()
