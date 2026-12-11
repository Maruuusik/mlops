"""Нагрузочное тестирование сервиса прогноза цен.

Запуск (сервис уже поднят):

    .venv/Scripts/python -m locust -f locustfile.py --host http://127.0.0.1:5000
    # без веб-интерфейса:
    .venv/Scripts/python -m locust -f locustfile.py --host http://127.0.0.1:5000 \
        --headless -u 20 -r 5 -t 30s

Токен берётся из переменной окружения ``APP_TOKEN`` (по умолчанию ``change_me``,
как в ``.env.example``).
"""

import os
import random

from locust import HttpUser, between, task

TOKEN = os.getenv("APP_TOKEN", "change_me")


def random_payload() -> dict:
    """Случайная, но правдоподобная квартира."""
    total_floors = random.randint(1, 25)
    return {
        "area": round(random.uniform(20, 120), 1),
        "rooms": random.choice([0, 1, 2, 3]),
        "total_floors": total_floors,
        "floor": random.randint(1, total_floors),
    }


class PredictUser(HttpUser):
    """Пользователь, который шлёт запросы на прогноз и заглядывает на дашборд."""

    wait_time = between(0.5, 2.0)

    @task(6)
    def predict(self):
        with self.client.post(
            "/api/numbers",
            json=random_payload(),
            headers={"Authorization": f"Bearer {TOKEN}"},
            catch_response=True,
            name="/api/numbers",
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:120]}")
            elif response.json().get("status") != "success":
                response.failure(f"Ответ сервиса: {response.text[:120]}")

    @task(2)
    def dashboard(self):
        self.client.get("/dashboard", name="/dashboard")

    @task(1)
    def index(self):
        self.client.get("/", name="/")
