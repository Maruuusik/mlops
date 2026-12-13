import argparse
import time

from flask import Flask, render_template, request
from logging.config import dictConfig

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
}

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = { config['APP_TOKEN']: "user1", }

@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]

import joblib

try:
    from . import predict as prediction_models
except ImportError:
    import predict as prediction_models

try:
    from . import db as storage
except ImportError:
    import db as storage

# Модель по умолчанию задаётся в .env
MODEL_NAME = config.get("MODEL_NAME", "baseline_const")


def load_predictor(name):
    """Возвращает predict(X) по имени модели из predict.py или пути к .pkl."""
    if name in prediction_models.MODELS:
        return prediction_models.MODELS[name]
    return joblib.load(name).predict


app.config["predict"] = load_predictor(MODEL_NAME)
app.config["model_name"] = MODEL_NAME


def parse_features(data):
    """Валидирует входные данные и возвращает признаки для predict.py."""
    total_meters = float(data["area"])
    floors_count = int(data["total_floors"])
    rooms = int(data["rooms"])
    floor = int(data["floor"])

    if total_meters <= 0:
        raise ValueError("Площадь должна быть больше нуля")
    if floors_count <= 0:
        raise ValueError("Этажей в доме должно быть больше нуля")
    if not 1 <= floor <= floors_count:
        raise ValueError("Этаж квартиры должен быть в пределах дома")
    if rooms < 0:
        raise ValueError("Количество комнат не может быть отрицательным")

    return {
        "total_meters": total_meters,
        "floors_count": floors_count,
        "rooms": rooms,
        "floor": floor,
        "rooms_1": rooms == 1,
        "rooms_2": rooms == 2,
        "rooms_3": rooms >= 3,
        "first_floor": floor == 1,
        "last_floor": floor == floors_count,
    }


def log_request(features, prediction, latency_ms, status="success", error=None):
    """Пишет запрос в SQLite для дашборда; сбой логирования не ломает ответ."""
    try:
        storage.log_prediction(
            model=app.config["model_name"],
            features=features,
            prediction=prediction,
            latency_ms=latency_ms,
            status=status,
            error=error,
        )
    except Exception as exc:  # noqa: BLE001 — логирование не должно ронять сервис
        app.logger.warning(f"Не удалось сохранить лог предсказания: {exc}")


# Маршрут для отображения формы
@app.route("/")
def index():
    return render_template("index.html")


# Мониторинг: агрегаты по логам предсказаний
@app.route("/dashboard")
def dashboard():
    return render_template(
        "dash.html",
        stats=storage.stats(),
        models=storage.per_model(),
        hours=storage.hourly_volume(),
        rows=storage.recent(50),
    )


# Чат по объявлениям (RAG на Haystack + Ollama)
@app.route("/chat")
def chat_page():
    return render_template("chat.html")


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question:
        return {"status": "error", "data": "Пустой вопрос"}, 400

    try:
        top_k = int(data.get("top_k", 5))
    except (TypeError, ValueError):
        top_k = 5

    try:
        # haystack и ollama тяжёлые — импортируем только когда чат реально нужен
        try:
            from . import llm_chat
        except ImportError:
            import llm_chat
        result = llm_chat.ask(question, top_k=top_k)
    except (RuntimeError, ValueError) as exc:
        app.logger.error(f"Chat error: {exc}")
        return {"status": "error", "data": str(exc)}, 503

    app.logger.info(f"Chat question: {question!r}, sources: {len(result['sources'])}")
    return {"status": "success", "answer": result["answer"], "sources": result["sources"]}


# Маршрут для обработки данных формы
@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():

    data = request.get_json(silent=True) or {}

    app.logger.info(f"Requst data: {data}")
    started = time.perf_counter()
    try:
        features = parse_features(data)
    except (KeyError, TypeError, ValueError) as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        message = "Ошибка парсинга данных" if isinstance(exc, (KeyError, TypeError)) else str(exc)
        log_request(data, prediction=None, latency_ms=latency_ms, status="error", error=message)
        return {"status": "error", "data": message}, 400

    row = [features[name] for name in prediction_models.FEATURES]
    try:
        price = int(app.config["predict"]([row])[0])
    except (NotImplementedError, RuntimeError) as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        app.logger.error(f"Model error: {exc}")
        log_request(features, prediction=None, latency_ms=latency_ms, status="error", error=str(exc))
        return {"status": "error", "data": str(exc)}, 501

    latency_ms = (time.perf_counter() - started) * 1000
    log_request(features, prediction=price, latency_ms=latency_ms)
    return {"status": "success", "data": price}


if __name__ == "__main__":
    """Parse arguments and run lifecycle steps"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Адрес, на котором поднимается сервис",
    )
    parser.add_argument("--port", type=int, default=5500, help="Порт сервиса (MLflow UI занимает 5000)")
    args = parser.parse_args()

    app.config["predict"] = load_predictor(args.model)
    app.config["model_name"] = args.model
    app.logger.info(f"Use model: {args.model}")
    app.run(host=args.host, port=args.port, debug=True)
