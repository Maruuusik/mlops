# Курс MLOps — сервис прогнозирования цен на жилье

Учебный проект по курсу MLOps: модель машинного обучения, которая по характеристикам
квартиры предсказывает её рыночную стоимость, сервис инференса вокруг неё и полный
MLOps-обвязка (DVC, MLflow, мониторинг, CI/CD, RAG-чат).

Репозиторий: <https://github.com/Maruuusik/mlops> — реализация семинарских заданий курса
[labintsev/mlops](https://github.com/labintsev/mlops) (исходный код и материалы лекций).
Папка с [лекциями курса](https://drive.google.com/drive/folders/1HsI7IYoc-BrBrA6SRhxm1tzyCLtwnKht?usp=sharing).

## Дизайн-документ

Основной артефакт первой темы — [`design_doc.md`](design_doc.md): постановка задачи,
признаки и целевая переменная, метрики (MAE/RMSE/R² и целевые значения), архитектура,
контракты API, план версионирования данных и экспериментов, мониторинг, риски
и ответы на открытые вопросы.

## Защита семинаров

Отчёт по семинарам сдаётся в личной беседе. Каждая тема — отдельная ветка, влитая в `main`
через pull request. Ветки после PR не удаляются.

| № | Тема | Ветка | Что внутри |
| --- | --- | --- | --- |
| 1 | Разработка дизайн-документа | [`design-doc`](https://github.com/Maruuusik/mlops/tree/design-doc) | `design_doc.md` |
| 2 | Внедрение DVC | `dvc` | версионирование `data/`, `features/`, пайплайн `dvc.yaml` |
| 3 | Внедрение MLflow | `mlflow` | трекинг экспериментов, Model Registry, загрузка `champion` |
| 4 | Внедрение дашборда мониторинга, CI/CD GitHub Actions | `monitoring-ci-cd` | SQLite-логи, `/dashboard`, `locustfile.py`, `.github/workflows/ci.yml` |
| 5 | Внедрение чата Haystack + Ollama | `haystack-chat` | `extract_descriptions.py`, `service/llm_chat.py`, UI чата |

### Соответствие методичке

| Требование методички | Где выполнено |
| --- | --- |
| Дизайн-документ в корне проекта | `design_doc.md` |
| `dvc init`, remote **вне** папки проекта, папка `data` под контролем DVC | `.dvc/config` (`url = ../../mlops-dvcstore`), `data.dvc` |
| `dvc push` / `dvc pull` для нескольких наборов xlsx | четыре набора в `data/`, команды в разделе «DVC» |
| MLflow — отдельное приложение в отдельной консоли, порт 5000 у MLflow, Flask на 5500 | `mlflow ui --port 5000`; `python service/app.py` → `http://127.0.0.1:5500` |
| Дашборд мониторинга, история запросов в SQLite | `GET /dashboard`, `service/db.py`, `service/predictions.db` |
| CI-пайплайн: линтер и тесты | `.github/workflows/ci.yml` (`ruff check .`, `pytest`) |
| Haystack RAG + Ollama, каждое объявление векторизуется в `extract_descriptions.py`, топ-K описаний в контексте | `extract_descriptions.py` (таблица `embeddings`), `service/llm_chat.py` (`top_k`) |
| Модели `qwen2.5:3b` (генерация) и `nomic-embed-text` (эмбеддинги) | `.env.example`, `service/llm_chat.py`, страница `/chat` |

## Архитектура сервиса

![](img/arch.png)

## Как запустить

1. Клонируйте репозиторий:

```bash
git clone https://github.com/Maruuusik/mlops.git
cd mlops
```

2. Создайте venv и установите зависимости:

```bash
python -m venv venv
venv/Scripts/activate      # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

3. Скопируйте `.env.example` в `.env` и задайте свой `APP_TOKEN`.

4. Запустите сервис (модель по умолчанию берётся из `MODEL_NAME` в `.env`):

```sh
python service/app.py
# или с явным указанием модели из service/predict.py
python service/app.py -m baseline_const
```

Веб-приложение доступно по ссылке <http://127.0.0.1:5500>,
API endpoint — <http://127.0.0.1:5500/api/numbers>.

Чтобы добавить новую модель, объявите функцию `def my_model(X): ...` в `service/predict.py`
и зарегистрируйте её в словаре `MODELS` — после этого её можно выбрать через `-m` / `MODEL_NAME`.

## Сбор данных

Для сбора данных используется расширение
[Instant Data Scraper](https://chromewebstore.google.com/detail/instant-data-scraper/ofaokhiedipichpaobibbnahnkdoiiah?pli=1):
выгрузки карточек объявлений сохраняются в `data/*.xlsx`.

Реальные выгрузки в репозиторий не попадают (персональные данные и правила сервиса).
Чтобы пайплайн воспроизводился на чистой машине, в ветке `dvc` добавлен генератор
синтетических данных того же формата — `scripts/generate_sample_data.py`.

### Признаки

Используемые данные включают следующие характеристики:

* Площадь жилья
* Количество комнат
* Этаж квартиры
* Этажей в доме

После предобработки получается 7 признаков: `total_meters`, `floors_count`,
`rooms_1`, `rooms_2`, `rooms_3`, `first_floor`, `last_floor` (подробнее — в дизайн-документе).

## Версионирование данных и признаков (DVC)

Данные (`data/`) и признаки (`features/`) в git не хранятся — ими управляет DVC.
В репозитории лежат только метаданные и описание пайплайна.

```sh
# 1. Данные: сгенерировать синтетическую выгрузку нужного формата
python scripts/generate_sample_data.py --out data --files 4 --rows 300

# 2. Поставить папку под контроль версий DVC и залить в remote
dvc add data
dvc remote add -d local ../mlops-dvcstore   # локальная папка; можно S3/GDrive/SSH
dvc push

# 3. Пересчитать признаки: data/*.xlsx -> features/*.csv
dvc repro
```

| Файл | Назначение |
|------|------------|
| `data.dvc` | хеш версии папки `data/` (сами xlsx лежат в DVC-кеше и remote) |
| `dvc.yaml` | стадия `features`: `python preprocess.py`, её зависимости и выходы |
| `dvc.lock` | зафиксированные хеши входов и выходов стадии |
| `scripts/generate_sample_data.py` | генератор синтетических выгрузок domclick |

### Несколько наборов данных: push/pull по отдельности

В `data/` лежат четыре независимых набора (Москва, Санкт-Петербург, Казань,
Новосибирск), все — под одним `data.dvc`. DVC умеет заливать и забирать их как
все вместе, так и по отдельности:

```sh
dvc push                                                   # все наборы в remote
dvc push data/domclick_москва.xlsx data/domclick_казань.xlsx   # только нужные
dvc pull data/domclick_казань.xlsx                          # вернуть один набор
dvc status                                                  # проверить, что всё синхронно
```

Новая версия набора (например, свежая выгрузка вместо старой) фиксируется так:
`dvc add data` → новый хеш в `data.dvc` → `git commit` → `dvc push`. Прежняя версия
остаётся в кеше/remote, вернуться к ней — `git checkout <commit> -- data.dvc && dvc checkout`.

Воспроизведение на чистой машине:

```sh
git clone https://github.com/Maruuusik/mlops && cd mlops
pip install -r requirements.txt
dvc pull    # скачать data/ из remote
dvc repro   # пересчитать features/
```

Remote `local` — это папка рядом с репозиторием (`../mlops-dvcstore`), поэтому на
другой машине путь нужно указать заново, иначе `dvc pull` не найдёт кеш:

```sh
dvc remote modify local url /абсолютный/путь/к/mlops-dvcstore
# либо создать новый: dvc remote add -d local /абсолютный/путь && dvc push
```

Ровно поэтому реальные данные и не лежат в git: DVC-кеш живёт отдельно
(S3, SSH, Google Drive или локальная папка), а в репозитории остаются только хеши.

## Эксперименты и реестр моделей (MLflow)

Обучение идёт с логированием в MLflow, локальный трекинг хранится в `mlflow.db` (SQLite):

```sh
dvc repro                     # подготовить features/train_features.csv
python train.py               # обучить linear / ridge / forest и выбрать лучшую по MAE
# MLflow UI — отдельное приложение, поднимается в отдельной консоли:
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # UI на http://127.0.0.1:5000
```

Порт `5000` у MLflow и порт `5500` у Flask-сервиса разведены специально: `mlflow ui`
крутится в своей консоли, приложение — в своей, они не конфликтуют.

Что попадает в эксперимент `flat_price`:

| Сущность | Содержимое |
|----------|------------|
| Параметры | имя модели, число признаков, размер теста, seed, `log1p`-преобразование таргета |
| Метрики | MAE, RMSE, R², MAPE + MAE на срезах по комнатности (`rooms_*`) и типу этажа (`floor_type_*`) |
| Артефакты | `coefficients.json`, `test_predictions.csv`, `predictions.png` (факт vs прогноз) |
| Модель | версия в Registry `LinReg`, лучшей присваивается алиас `champion` |

Сервис загружает модель по алиасу `models:/LinReg@champion`, поэтому в прод
попадает ровно та версия, которую `train.py` признал лучшей:

```sh
MODEL_NAME=lin_reg python service/app.py          # прогноз обученной моделью
MODEL_NAME=baseline_const python service/app.py   # константный бейзлайн
```

Результаты запуска на синтетической выборке (1172 объявления, 4 города):

| Модель | MAE, ₽ | RMSE, ₽ | R² |
|--------|--------|---------|----|
| `linear` | 2 761 411 | 3 519 856 | 0.562 |
| `ridge` (champion) | 2 760 914 | 3 520 257 | 0.562 |
| `forest` | 2 931 485 | 3 754 589 | 0.502 |
| `baseline_const` (10 млн ₽) | 4 037 125 | — | — |

## Мониторинг предсказаний

Каждый запрос к `/api/numbers` пишется в SQLite (`service/predictions.db`): время,
модель, признаки, прогноз, латентность, статус (`success`/`error`) и текст ошибки.
Файл базы в git не попадает, путь переопределяется переменной `PREDICTION_DB`.

```sh
python service/app.py
# форма:    http://127.0.0.1:5500/
# дашборд:  http://127.0.0.1:5500/dashboard
```

Дашборд показывает число запросов, долю ошибок, среднюю и максимальную латентность,
средний прогноз, разрезы по моделям и по часам, а также последние 50 запросов.

Нагрузочное тестирование — `locustfile.py` (предикты + дашборд + главная страница):

```sh
python -m locust -f locustfile.py --host http://127.0.0.1:5500                        # UI на :8089
python -m locust -f locustfile.py --host http://127.0.0.1:5500 --headless -u 20 -r 5 -t 30s
```

## CI/CD (GitHub Actions)

`.github/workflows/ci.yml` запускается на каждый push в `main` и на pull request:
ставит зависимости из `requirements-ci.txt` (без `dvc`, `jupyter`, `haystack` — тестам
они не нужны, а сборку замедляют в разы), затем выполняет `ruff check .` и `pytest`.

Те же проверки локально:

```sh
ruff check .
pytest
```

| Файл | Что проверяет |
|------|---------------|
| `tests/test_service.py` | форма, токен-авторизация, валидация входа, коды ответов, запись логов, дашборд |
| `tests/test_preprocess.py` | извлечение id и признаков из выгрузки, дедупликация, фильтрация битых строк |
| `tests/test_descriptions.py` | тексты объявлений, упаковка/распаковка векторов, запись эмбеддингов в базу |
| `pyproject.toml` | конфигурация `ruff` (только ошибки, ломающие код) и `pytest` |

## RAG-чат по объявлениям (Haystack + Ollama)

Чат отвечает на вопросы вида «найди двушку с ремонтом рядом с метро», опираясь на
тексты объявлений, а не только на числовые признаки.

1. `extract_descriptions.py` собирает описания, адреса и метро в `features/listings.db`
   (таблица `listings`, по одному объявлению на строку) и **там же векторизует каждое
   объявление** моделью `nomic-embed-text` через Ollama — векторы пишутся в таблицу
   `embeddings` той же базы (float32 BLOB, `dim`, имя модели). Так тяжёлая векторизация
   выполняется один раз при сборке базы, а не на первом запросе пользователя.
2. `service/llm_chat.py` грузит готовые векторы в `InMemoryDocumentStore` и собирает
   пайплайн: `OllamaTextEmbedder` (эмбеддинг вопроса) → `InMemoryEmbeddingRetriever(top_k)`
   → `ChatPromptBuilder` → `OllamaChatGenerator`. Топ-K ближайших описаний подставляются
   в промпт как контекст. Если векторов в базе нет (старая база или `--skip-embeddings`),
   они досчитываются при первом запросе.
3. `service/app.py` отдаёт страницу `/chat` и эндпоинт `POST /api/chat`
   (`top_k` по умолчанию 5, можно передать в теле запроса).

```sh
ollama serve                       # локальный сервер Ollama (по умолчанию :11434)
ollama pull qwen2.5:3b             # генерация ответа
ollama pull nomic-embed-text       # эмбеддинги для поиска
python extract_descriptions.py     # data/*.xlsx -> listings + embeddings
# офлайн-вариант: python extract_descriptions.py --skip-embeddings
python service/app.py              # форма чата: http://127.0.0.1:5500/chat
```

Проверить, что векторы легли в базу:

```sh
python -c "import sqlite3; c=sqlite3.connect('features/listings.db'); \
print(c.execute('SELECT model, dim, COUNT(*) FROM embeddings GROUP BY model, dim').fetchone())"
```

Запрос к API и ответ:

```sh
curl -X POST http://127.0.0.1:5500/api/chat \
  -H "Authorization: Bearer $APP_TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "двушка с ремонтом рядом с метро", "top_k": 5}'
```

```json
{
  "status": "success",
  "answer": "Подходящие варианты: ...",
  "sources": [{"id": "100001", "url": "https://domclick.ru/card/sale__flat__100001",
               "title": "2-комн. · 52,3 м² · 7/14 эт.", "city": "Москва",
               "price": 14900000, "score": 0.83}]
}
```

Если Ollama недоступен, `/api/chat` возвращает `503` с подсказкой, что именно
запустить, — при этом прогноз цен, форма и дашборд продолжают работать.

## Содержание курса

### Тема 1. Введение в MLOps

* Введение в MLOps
* Бизнес анализ
* Дизайн документ

### Тема 2 Data Ops

* Форматы и модели данных
* Настройка конвеера сбора данных
* Отбор и разметка данных. Несбалансированные выборки
* Аугментация данных
* Предварительная обработка признаков

### Тема 3 Model Ops

* Разделение выборки и утечка данных
* Постановка задачи ML
* Виды моделей ML и рекомендации по выбору
* Выбор функции потерь
* Ансамбли моделей
* Разработка, трекинг и логирование
* Mlflow: сценарии, архитектура, альтернативы
* Auto ML
* Распределенное обучение
* Офлайн оценка
* Оценка подмножеств (срезов) данных

### Тема 4 Dev Ops

* Разработка моделей предиктивной аналитики и оценка метрик
* Внедрение моделей в бизнес
* Инфраструктура инференса моделей

### Тема 5 LLM Ops

* Модель, промпты и данные
* RAG и оценка качества
* Развертывание и мониторинг

## Лицензирование

Этот проект распространяется под лицензией MIT.
Смотрите файл LICENSE для деталей.

## Автор

* GitHub: [@Maruuusik](https://github.com/Maruuusik)
* Проект выполнен по материалам курса MLOps (Финансовый университет), автор материалов:
  ailabintsev@fa.ru
