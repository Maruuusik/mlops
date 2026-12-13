"""RAG-чат по описаниям объявлений (Haystack + Ollama).

Пайплайн:

1. вопрос пользователя -> ``OllamaTextEmbedder`` (эмбеддинг запроса);
2. ``InMemoryEmbeddingRetriever`` находит top_k объявлений, близких по смыслу;
3. ``ChatPromptBuilder`` подставляет их тексты в промпт;
4. ``OllamaChatGenerator`` формулирует ответ по-русски и ссылается на объявления.

Векторы объявлений считает ``extract_descriptions.py`` и хранит в таблице
``embeddings`` базы ``features/listings.db``; сервис только загружает их в память.
Если векторов в базе нет (старая база или запуск с ``--skip-embeddings``), они
досчитываются через Ollama при первом запросе и кешируются в процессе.

Модели Ollama (по рекомендации методички):

    ollama pull qwen2.5:3b          # модель генерации
    ollama pull nomic-embed-text    # модель эмбеддингов

Настройки окружения: ``OLLAMA_URL``, ``OLLAMA_MODEL``, ``OLLAMA_EMBED_MODEL``,
``LISTINGS_DB`` (по умолчанию ``features/listings.db``).
"""

import os
import sqlite3
from array import array
from functools import lru_cache

SERVICE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SERVICE_DIR)
DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "features", "listings.db")

DEFAULT_TOP_K = 5

PROMPT_TEMPLATE = """Ты — помощник по подбору квартир. Отвечай по-русски,
кратко и только по фактам из фрагментов объявлений ниже.
Если подходящих объявлений нет — прямо скажи об этом.
В конце ответа перечисли id объявлений, на которые ты опирался.

Фрагменты объявлений:
{% for document in documents %}
---
Объявление {{ document.meta.id }}: {{ document.meta.title }}
Город: {{ document.meta.city }}; цена: {{ document.meta.price }} ₽;
площадь: {{ document.meta.area }} м²; этаж: {{ document.meta.floor }}/{{ document.meta.total_floors }}.
{{ document.content }}
{% endfor %}
---
Вопрос пользователя: {{ question }}"""


def settings() -> dict:
    """Настройки подключения к Ollama (читаются при каждом запросе)."""
    return {
        "url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
        "chat_model": os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        "embed_model": os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
    }


def listings_db_path() -> str:
    """Путь к SQLite с описаниями объявлений."""
    return os.getenv("LISTINGS_DB", DEFAULT_DB_PATH)


def unpack_vector(blob: bytes) -> list:
    """BLOB с float32-вектором -> список float (формат из extract_descriptions.py)."""
    values = array("f")
    values.frombytes(blob)
    return values.tolist()


def load_documents(db_path: str | None = None) -> list:
    """Читает объявления и готовые векторы из SQLite и собирает haystack Document."""
    from haystack import Document

    path = db_path or listings_db_path()
    if not os.path.exists(path):
        raise RuntimeError(
            f"Не найдена база объявлений '{path}'. Соберите её: python extract_descriptions.py"
        )

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(listings)")}
        select = [
            "id", "url", "title", "description", "price", "rooms", "area", "floor",
            "total_floors", "address", "metro", "city",
        ]
        if "content" in columns:  # базы, собранные extract_descriptions.py
            select.append("content")
        rows = connection.execute(f"SELECT {', '.join(select)} FROM listings").fetchall()

        vectors = {}
        try:
            vectors = {
                row["id"]: unpack_vector(row["vector"])
                for row in connection.execute("SELECT id, vector FROM embeddings")
            }
        except sqlite3.OperationalError:
            pass  # база без векторизации — досчитаем при первом запросе
    finally:
        connection.close()

    documents = []
    for row in rows:
        content = row["content"] if "content" in columns else None
        if not content:
            parts = [
                row["title"] or "",
                f"Адрес: {row['address']}" if row["address"] else "",
                f"Метро: {row['metro']}" if row["metro"] else "",
                f"Цена: {row['price']} ₽" if row["price"] else "",
                row["description"] or "",
            ]
            content = "\n".join(part for part in parts if part)
        if not content:
            continue
        documents.append(
            Document(
                content=content,
                embedding=vectors.get(row["id"]),
                meta={
                    "id": row["id"],
                    "url": row["url"],
                    "title": row["title"],
                    "city": row["city"],
                    "price": row["price"],
                    "rooms": row["rooms"],
                    "area": row["area"],
                    "floor": row["floor"],
                    "total_floors": row["total_floors"],
                },
            )
        )
    if not documents:
        raise RuntimeError(f"В базе '{path}' нет объявлений с описанием")
    return documents


@lru_cache(maxsize=1)
def _index():
    """Индекс объявлений в памяти: готовые векторы из базы + store. Строится один раз."""
    from haystack.document_stores.in_memory import InMemoryDocumentStore

    documents = load_documents()
    missing = [doc for doc in documents if not doc.embedding]
    if missing:
        # Обычно векторы уже посчитаны extract_descriptions.py — считаем только недостающие
        from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder

        config = settings()
        embedder = OllamaDocumentEmbedder(model=config["embed_model"], url=config["url"])
        try:
            embedded = embedder.run(documents=missing)["documents"]
        except Exception as exc:  # noqa: BLE001 — сеть/Ollama недоступны
            raise RuntimeError(
                f"Не удалось получить эмбеддинги из Ollama ({config['url']}, "
                f"модель {config['embed_model']}): {exc}. Проверьте, что Ollama запущен "
                "и модель скачана, а база собрана с векторами: python extract_descriptions.py"
            ) from exc
        by_id = {doc.meta.get("id"): doc for doc in embedded}
        documents = [by_id.get(doc.meta.get("id"), doc) for doc in documents]

    store = InMemoryDocumentStore()
    store.write_documents(documents)
    return store


def build_pipeline(store, top_k: int = DEFAULT_TOP_K):
    """Собирает пайплайн: эмбеддинг вопроса -> поиск -> промпт -> ответ LLM."""
    from haystack import Pipeline
    from haystack.components.builders import ChatPromptBuilder
    from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.components.embedders.ollama import OllamaTextEmbedder
    from haystack_integrations.components.generators.ollama import OllamaChatGenerator

    config = settings()
    pipeline = Pipeline()
    pipeline.add_component(
        "embedder", OllamaTextEmbedder(model=config["embed_model"], url=config["url"])
    )
    pipeline.add_component(
        "retriever", InMemoryEmbeddingRetriever(document_store=store, top_k=top_k)
    )
    pipeline.add_component(
        "prompt_builder",
        ChatPromptBuilder(
            template=[ChatMessage.from_user(PROMPT_TEMPLATE)],
            required_variables=["question", "documents"],
        ),
    )
    pipeline.add_component(
        "llm",
        OllamaChatGenerator(
            model=config["chat_model"],
            url=config["url"],
            timeout=120,
            generation_kwargs={"temperature": 0.2},
        ),
    )
    pipeline.connect("embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "prompt_builder.documents")
    pipeline.connect("prompt_builder.prompt", "llm.messages")
    return pipeline


def ask(question: str, top_k: int = DEFAULT_TOP_K) -> dict:
    """Отвечает на вопрос по описаниям объявлений и возвращает источники.

    Возвращает ``{"answer": str, "sources": [...]}``; при недоступном Ollama
    или пустой базе выбрасывает ``RuntimeError`` с подсказкой.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("Пустой вопрос")

    try:
        from haystack import Pipeline  # noqa: F401  — проверяем, что haystack установлен
    except ImportError as exc:
        raise RuntimeError(
            "RAG-чат недоступен: не установлен haystack. Выполните pip install -r requirements.txt"
        ) from exc

    pipeline = build_pipeline(_index(), top_k=top_k)
    try:
        result = pipeline.run(
            {"embedder": {"text": question}, "prompt_builder": {"question": question}},
            include_outputs_from={"retriever"},
        )
    except Exception as exc:  # noqa: BLE001 — сеть/Ollama/таймаут
        raise RuntimeError(f"Ollama не ответил: {exc}") from exc

    replies = result.get("llm", {}).get("replies") or []
    answer = replies[0].text if replies else "Не удалось получить ответ от модели."
    sources = [
        {
            "id": doc.meta.get("id"),
            "url": doc.meta.get("url"),
            "title": doc.meta.get("title"),
            "city": doc.meta.get("city"),
            "price": doc.meta.get("price"),
            "score": round(float(doc.score or 0), 4),
        }
        for doc in result.get("retriever", {}).get("documents", [])
    ]
    return {"answer": answer, "sources": sources}
