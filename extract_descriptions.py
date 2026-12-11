"""extract_descriptions.py — складывает описания объявлений в SQLite для RAG-чата.

Для чата по объявлениям нужны не только числа, но и текст: описания, адреса,
метро. Скрипт читает те же Excel-выгрузки, что и ``preprocess.py`` (их же
версионирует DVC), и собирает таблицу ``listings`` в ``features/listings.db``.

Запуск::

    python extract_descriptions.py                      # data/*.xlsx -> features/listings.db
    python extract_descriptions.py --data data --db features/listings.db

Чат использует базу через ``service/llm_chat.py`` (Haystack + Ollama): сначала
находит похожие по смыслу объявления, затем отвечает по их текстам со ссылками.
"""

import argparse
import glob
import os
import re
import sqlite3
import sys

import pandas as pd

from preprocess import extract_features_from_text, extract_id_from_url, find_id_column

SCHEMA = """
CREATE TABLE IF NOT EXISTS listings (
    id           TEXT PRIMARY KEY,
    url          TEXT NOT NULL,
    title        TEXT,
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

    return {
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
    """Пересоздаёт таблицу listings и записывает собранные объявления."""
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.executescript(SCHEMA)
        connection.execute("DELETE FROM listings")
        connection.executemany(
            """
            INSERT OR REPLACE INTO listings
                (id, url, title, description, price, rooms, area, floor,
                 total_floors, address, metro, city, source_file)
            VALUES (:id, :url, :title, :description, :price, :rooms, :area, :floor,
                    :total_floors, :address, :metro, :city, :source_file)
            """,
            listings,
        )
        connection.commit()
    return len(listings)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Описания объявлений -> SQLite для RAG-чата")
    parser.add_argument("--data", default="data", help="папка с xlsx-выгрузками")
    parser.add_argument("--db", default=os.path.join("features", "listings.db"),
                        help="путь к SQLite-базе")
    args = parser.parse_args()

    listings = collect(args.data)
    if not listings:
        raise SystemExit("Не удалось собрать ни одного объявления")

    total = write_db(listings, args.db)
    with_description = sum(1 for item in listings if item["description"])
    print(f"\nСохранено {total} объявлений в '{args.db}' (с описанием: {with_description})")


if __name__ == "__main__":
    main()
