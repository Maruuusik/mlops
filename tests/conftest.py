"""Общие настройки тестов: пути импорта и тестовая БД.

Тесты запускаются из корня репозитория (``pytest``), поэтому в ``sys.path``
нужно добавить корень (для ``preprocess``) и каталог ``service`` (для ``app``).
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVICE_DIR = os.path.join(PROJECT_ROOT, "service")

for path in (PROJECT_ROOT, SERVICE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)
