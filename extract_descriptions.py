"""extract_descriptions.py — собирает базу объявлений для RAG-чата (тексты + векторы).

Для чата по объявлениям нужны не только числа, но и текст: описания, адреса,
метро. Скрипт читает те же Excel-выгрузки, что и ``preprocess.py`` (их же
версионирует DVC), и делает две вещи:

1. собирает таблицу ``listings`` в ``features/listings.db`` (текст объявления и метаданные);
2. **векторизует каждое объявление** моделью ``nomic-embed-text`` через Ollama и
   сохраняет вектор в таблицу ``embeddings`` той же базы — сервис при запросе только
   ищет по готовым векторам, а не считает их на лету.

Запуск::

    python extract_descriptions.py                     # data/*.xlsx -> база + векторы
    python extract_descriptions.py --skip-embeddings   # офлайн: только тексты
    python extract_descriptions.py --embed-model nomic-embed-text --ollama-url http://localhost:11434

Чат использует базу через ``service/llm_chat.py`` (Haystack + Ollama): сначала
находит top-K похожих по смыслу объявлений, затем отвечает по их текстам со ссылками.
"""

import argparse
import glob
import os
import re
import sqlite3
import sys
from array import array
from datetime import datetime, timezone

import pandas as pd

from preprocess import extract_features_from_text, extract_id_from_url, find_id_column

DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
BATCH_SIZE = 16

SCHEMA = """
CREATE TABLE IF NOT EXISTS listings (
    id           TEXT PRIMARY KEY,
    url          TEXT NOT NULL,
    title        TEXT,
    content      TEXT,
    description  TEXT,
    price        INTEGER,
    rooms        INTEGER,
    area         REAL,
    floor        INTEGER,
    total_floors INTEGER,
    address      TEXT,
    metro        TEXT,
    city         TEXT,
    source_file  TEXT
);
CREATE INDEX IF NOT EXISTS idx_listings_city ON listings (city);

-- Векторная база: по одному эмбеддингу на объявление, считается при сборке базы
CREATE TABLE IF NOT EXISTS embeddings (
    id     TEXT PRIMARY KEY REFERENCES listings (id) ON DELETE CASCADE,
    model  TEXT NOT NULL,
    dim    INTEGER NOT NULL,
    vector BLOB NOT NULL
);

-- Служебные сведения: какой моделью считались векторы и когда
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


def flatten(text: str) -> str:
    """Убирает экранированные переводы строк и лишние пробелы."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", text).strip()


def detect_columns(df: pd.DataFrame) -> dict:
    """Определяет роли колонок по содержимому (заголовки выгрузки нечитаемые)."""
    roles = {"url": None, "description": None, "price": None, "area": None,
             "floor": None, "metro": None, "address": None}

    roles["url"] = find_id_column(df)

    best_len, best_col = 0, None
    for col in df.columns:
        if col == roles["url"]:
            continue
        values = [flatten(v) for v in df[col]]
        if not values:
            continue
        avg_len = sum(len(v) for v in values) / len(values)
        # описание — самая длинная колонка, в ней есть переводы строк
        if avg_len > best_len and any("\n" in v for v in values):
            best_len, best_col = avg_len, col
    roles["description"] = best_col

    for col in df.columns:
        if col in (roles["url"], roles["description"]):
            continue
        values = [flatten(v) for v in df[col]]
        if not values:
            continue
        sample = " ".join(values[:20])
        if roles["price"] is None and "₽" in sample:
            roles["price"] = col
        elif roles["area"] is None and re.search(r"м[²2]", sample):
            roles["area"] = col
        elif roles["floor"] is None and "эт." in sample:
            roles["floor"] = col
        elif roles["metro"] is None and "мин" in sample:
            roles["metro"] = col
        elif roles["address"] is None and re.search(r"д\.\s*\d+", sample):
            roles["address"] = col

    return roles


def parse_city(address: str) -> str | None:
    """Первый элемент адреса — город ('Москва, ул. Тверская, д. 5')."""
    if not address:
        return None
    city = address.split(",")[0].strip()
    return city or None


def build_title(numbers: dict) -> str:
    """Короткий заголовок объявления из извлечённых чисел ('2-комн. · 54,3 м² · 7/12 эт.')."""
    parts = []
    rooms = numbers.get("rooms")
    if rooms is not None:
        parts.append("Студия" if rooms == 0 else f"{rooms}-комн.")
    if numbers.get("area"):
        parts.append(f"{numbers['area']:.1f} м²".replace(".", ","))
    if numbers.get("floor") and numbers.get("total_floors"):
        parts.append(f"{numbers['floor']}/{numbers['total_floors']} эт.")
    return " · ".join(parts)


def document_text(listing: dict) -> str:
    """Текст объявления для векторизации и промпта — единый источник для чата."""
    parts = [
        listing.get("title") or "",
        f"Адрес: {listing['address']}" if listing.get("address") else "",
        f"Метро: {listing['metro']}" if listing.get("metro") else "",
        f"Цена: {listing['price']} ₽" if listing.get("price") else "",
        listing.get("description") or "",
    ]
    return "\n".join(part for part in parts if part)


def pack_vector(vector) -> bytes:
    """float32-массив -> BLOB: компактно и достаточно точно для косинусной близости."""
    return array("f", vector).tobytes()


def unpack_vector(blob: bytes) -> list:
    """BLOB -> список float (обратная операция к pack_vector)."""
    values = array("f")
    values.frombytes(blob)
    return values.tolist()


def _make_embedder(model: str, url: str):
    """OllamaDocumentEmbedder из Haystack; импорт ленивый — haystack тяжёлый."""
    from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder

    return OllamaDocumentEmbedder(model=model, url=url, batch_size=BATCH_SIZE)


def embed_listings(listings: list[dict], model: str, url: str) -> dict:
    """Векторизует каждое объявление через Ollama и возвращает {id: вектор}."""
    from haystack import Document

    documents = [
        Document(content=item.get("content") or document_text(item), meta={"id": item["id"]})
        for item in listings
    ]
    embedder = _make_embedder(model, url)
    try:
        embedded = embedder.run(documents=documents)["documents"]
    except Exception as exc:  # noqa: BLE001 — сеть/Ollama/таймаут
        raise RuntimeError(
            f"Не удалось получить эмбеддинги из Ollama ({url}, модель {model}): {exc}. "
            f"Проверьте, что Ollama запущен и модель скачана: ollama pull {model}"
        ) from exc
    return {doc.meta["id"]: doc.embedding for doc in embedded}


def write_embeddings(db_path: str, vectors: dict, model: str) -> int:
    """Сохраняет векторы в таблицу embeddings (только для объявлений из listings)."""
    if not vectors:
        return 0
    with sqlite3.connect(db_path) as connection:
        connection.executescript(SCHEMA)
        known = {row[0] for row in connection.execute("SELECT id FROM listings")}
        rows = [
            (listing_id, model, len(vector), pack_vector(vector))
            for listing_id, vector in vectors.items()
            if listing_id in known and vector
        ]
        connection.execute("DELETE FROM embeddings")
        connection.executemany(
            "INSERT OR REPLACE INTO embeddings (id, model, dim, vector) VALUES (?, ?, ?, ?)",
            rows,
        )
        for key, value in (
            ("embedding_model", model),
            ("embedded_at", datetime.now(timezone.utc).isoformat(timespec="seconds")),
            ("embedded_count", str(len(rows))),
        ):
            connection.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value)
            )
        connection.commit()
    return len(rows)


def row_to_listing(row, roles: dict, source_file: str) -> dict | None:
    """Превращает строку выгрузки в запись таблицы listings."""
    url = flatten(row.get(roles["url"], "")) if roles["url"] is not None else ""
    listing_id = extract_id_from_url(url)
    if listing_id is None:
        return None

    description = flatten(row.get(roles["description"], "")) if roles["description"] else ""
    address = flatten(row.get(roles["address"], "")) if roles["address"] else ""
    metro = flatten(row.get(roles["metro"], "")) if roles["metro"] else ""

    # Числа берём теми же регулярками, что и пайплайн признаков
    numbers = extract_features_from_text(" | ".join(str(v) for v in row.values if str(v).strip()))
    if not str(url).startswith("http"):
        url = f"https://domclick.ru/card/sale__flat__{listing_id}"

    listing = {
        "id": listing_id,
        "url": url,
        "title": build_title(numbers) or description[:80],
        "description": description,
        "price": numbers["price"],
        "rooms": numbers["rooms"],
        "area": numbers["area"],
        "floor": numbers["floor"],
        "total_floors": numbers["total_floors"],
        "address": address,
        "metro": metro,
        "city": parse_city(address),
        "source_file": source_file,
    }
    # content — ровно тот текст, который векторизуется и попадает в промпт чата
    listing["content"] = document_text(listing)
    return listing


def read_excel(path: str) -> pd.DataFrame:
    """Читает выгрузку Instant Data Scraper (без шапки, все значения строками)."""
    return pd.read_excel(path, header=None, dtype=str).fillna("")


def collect(data_dir: str) -> list[dict]:
    """Собирает записи из всех xlsx-файлов каталога, убирая дубли по id."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.xls*")))
    if not files:
        print(f"В папке '{data_dir}' не найдено Excel-файлов.")
        return []

    listings: dict[str, dict] = {}
    for path in files:
        df = read_excel(path)
        roles = detect_columns(df)
        if roles["url"] is None:
            print(f"  ⚠ не найдена колонка со ссылкой в {os.path.basename(path)}")
            continue
        for _, row in df.iterrows():
            listing = row_to_listing(row, roles, os.path.basename(path))
            if listing and listing["id"] not in listings:
                listings[listing["id"]] = listing
        print(f"  {os.path.basename(path)}: всего уникальных id {len(listings)}")
    return list(listings.values())


def write_db(listings: list[dict], db_path: str) -> int:
    """Пересоздаёт таблицы базы и записывает собранные объявления."""
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    rows = []
    for item in listings:
        row = dict(item)
        row.setdefault("content", document_text(row))
        rows.append(row)
    with sqlite3.connect(db_path) as connection:
        # База — артефакт сборки: пересоздать схему надёжнее, чем мигрировать
        connection.executescript(
            "DROP TABLE IF EXISTS embeddings;"
            "DROP TABLE IF EXISTS listings;"
            "DROP TABLE IF EXISTS meta;"
        )
        connection.executescript(SCHEMA)
        connection.executemany(
            """
            INSERT OR REPLACE INTO listings
                (id, url, title, content, description, price, rooms, area, floor,
                 total_floors, address, metro, city, source_file)
            VALUES (:id, :url, :title, :content, :description, :price, :rooms, :area, :floor,
                    :total_floors, :address, :metro, :city, :source_file)
            """,
            rows,
        )
        connection.commit()
    return len(listings)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Описания объявлений -> SQLite с векторами для RAG-чата"
    )
    parser.add_argument("--data", default="data", help="папка с xlsx-выгрузками")
    parser.add_argument("--db", default=os.path.join("features", "listings.db"),
                        help="путь к SQLite-базе")
    parser.add_argument(
        "--embed-model",
        default=os.getenv("OLLAMA_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        help="модель эмбеддингов Ollama",
    )
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        help="адрес сервера Ollama",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="не векторизовать объявления (офлайн-режим: сервис посчитает векторы сам)",
    )
    args = parser.parse_args()

    listings = collect(args.data)
    if not listings:
        raise SystemExit("Не удалось собрать ни одного объявления")

    total = write_db(listings, args.db)
    with_description = sum(1 for item in listings if item["description"])
    print(f"\nСохранено {total} объявлений в '{args.db}' (с описанием: {with_description})")

    if args.skip_embeddings:
        print("Векторизация пропущена (--skip-embeddings): чат посчитает её при первом запросе.")
        return

    print(f"Векторизую {total} объявлений моделью '{args.embed_model}' ({args.ollama_url})...")
    try:
        vectors = embed_listings(listings, args.embed_model, args.ollama_url)
    except RuntimeError as exc:
        print(f"\n⚠ {exc}")
        print(
            "Тексты сохранены, векторы нет: чат построит индекс лениво при первом запросе. "
            "Чтобы дописать векторы — запустите скрипт снова, когда Ollama будет доступен."
        )
        raise SystemExit(1) from exc

    saved = write_embeddings(args.db, vectors, args.embed_model)
    dim = len(next(iter(vectors.values()))) if vectors else 0
    print(f"Сохранено {saved} векторов (dim={dim}) в таблицу embeddings базы '{args.db}'")


if __name__ == "__main__":
    main()
