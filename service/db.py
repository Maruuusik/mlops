"""Хранилище логов предсказаний на SQLite.

Сервис пишет сюда каждый запрос к ``/api/numbers``, а страница ``/dashboard``
читает агрегаты и последние записи — так работает мониторинг качества и скорости
работы модели без внешней инфраструктуры.

Путь к базе задаётся переменной окружения ``PREDICTION_DB`` (по умолчанию
``service/predictions.db``); сам файл в git не попадает.
"""

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

SERVICE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(SERVICE_DIR, "predictions.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT    NOT NULL,
    model         TEXT    NOT NULL,
    total_meters  REAL,
    floors_count  INTEGER,
    rooms         INTEGER,
    floor_number  INTEGER,
    prediction    REAL,
    latency_ms    REAL,
    status        TEXT    NOT NULL,
    error         TEXT
);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_created_at
    ON prediction_logs (created_at);
"""

COLUMNS = (
    "id",
    "created_at",
    "model",
    "total_meters",
    "floors_count",
    "rooms",
    "floor_number",
    "prediction",
    "latency_ms",
    "status",
    "error",
)


def db_path() -> str:
    """Путь к базе: читается каждый раз, чтобы тесты могли его подменить."""
    return os.getenv("PREDICTION_DB", DEFAULT_DB_PATH)


def connect() -> sqlite3.Connection:
    """Открывает соединение и создаёт схему, если её ещё нет."""
    path = db_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def log_prediction(
    model: str,
    features: dict,
    prediction: float | None = None,
    latency_ms: float | None = None,
    status: str = "success",
    error: str | None = None,
) -> None:
    """Пишет одну запись о запросе к сервису."""
    with closing(connect()) as connection:
        connection.execute(
            """
            INSERT INTO prediction_logs
                (created_at, model, total_meters, floors_count, rooms,
                 floor_number, prediction, latency_ms, status, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                model,
                features.get("total_meters"),
                features.get("floors_count"),
                features.get("rooms"),
                features.get("floor"),
                prediction,
                latency_ms,
                status,
                error,
            ),
        )
        connection.commit()


def recent(limit: int = 50) -> list[dict]:
    """Последние записи (для таблицы на дашборде)."""
    with closing(connect()) as connection:
        rows = connection.execute(
            f"SELECT {', '.join(COLUMNS)} FROM prediction_logs "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def stats() -> dict:
    """Агрегаты для дашборда: объём, доля ошибок, средняя латентность и цена."""
    with closing(connect()) as connection:
        row = connection.execute(
            """
            SELECT
                COUNT(*)                                              AS total,
                SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END)     AS errors,
                AVG(latency_ms)                                       AS avg_latency_ms,
                MAX(latency_ms)                                       AS max_latency_ms,
                AVG(prediction)                                       AS avg_prediction,
                MIN(created_at)                                       AS first_seen,
                MAX(created_at)                                       AS last_seen
            FROM prediction_logs
            """
        ).fetchone()
    result = dict(row)
    total = result["total"] or 0
    result["error_rate"] = round((result["errors"] or 0) / total * 100, 2) if total else 0.0
    return result


def per_model() -> list[dict]:
    """Сколько запросов и какая средняя латентность у каждой модели."""
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT model,
                   COUNT(*)          AS requests,
                   AVG(latency_ms)   AS avg_latency_ms,
                   AVG(prediction)   AS avg_prediction
            FROM prediction_logs
            GROUP BY model
            ORDER BY requests DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def hourly_volume() -> list[dict]:
    """Распределение запросов по часам — простейший контроль дрейфа трафика."""
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT substr(created_at, 1, 13) AS hour,
                   COUNT(*)                  AS requests,
                   AVG(latency_ms)           AS avg_latency_ms
            FROM prediction_logs
            GROUP BY hour
            ORDER BY hour DESC
            LIMIT 24
            """
        ).fetchall()
    return [dict(row) for row in reversed(rows)]
