"""generate_sample_data.py — генератор синтетических выгрузок domclick.

Реальные выгрузки Instant Data Scraper не публикуются (персональные данные продавцов
и правила сервиса), поэтому для воспроизводимости пайплайна на чистой машине этот
скрипт создаёт Excel-файлы с *теми же* колонками и форматом значений, что и настоящие
выгрузки. Дальше по пайплайну разницы нет: ``preprocess.py``, ``extract_descriptions.py``
и ``train.py`` работают с ними как с обычными выгрузками.

Запуск::

    python scripts/generate_sample_data.py
    python scripts/generate_sample_data.py --out data --files 4 --rows 300 --seed 42

Свои реальные выгрузки просто кладутся в ``data/`` — генератор при этом не нужен.
"""

import argparse
import os
import random
import sys

import pandas as pd

# Заголовки колонок Instant Data Scraper (порядок важен — по ним ищут колонки парсеры)
HEADER = [
    "picture-image src",
    "s6L8c",
    "sNO6x href",
    "s6KKu",
    "s6KKu 2",
    "s6KKu 3",
    "sS4xs",
    "sgzUn",
    "si5bH",
    "s7NDB",
    "s5oAg",
]

CITIES = [
    {
        "city": "Москва",
        "price_m2": (235_000, 295_000),
        "streets": ["ул. Тверская", "Ленинский пр-т", "ул. Профсоюзная", "Кутузовский пр-т"],
        "metro": ["Тверская", "Ленинский проспект", "Калужская", "Кутузовская"],
    },
    {
        "city": "Санкт-Петербург",
        "price_m2": (175_000, 215_000),
        "streets": ["Невский пр-т", "ул. Садовая", "Московский пр-т", "наб. Фонтанки"],
        "metro": ["Невский проспект", "Садовая", "Технологический институт", "Гостиный двор"],
    },
    {
        "city": "Казань",
        "price_m2": (130_000, 165_000),
        "streets": ["ул. Баумана", "ул. Пушкина", "пр-т Победы", "ул. Достоевского"],
        "metro": ["Кремлёвская", "Площадь Тукая", "Горки", "Проспект Победы"],
    },
    {
        "city": "Новосибирск",
        "price_m2": (105_000, 140_000),
        "streets": ["Красный пр-т", "ул. Ленина", "ул. Кирова", "Вокзальная магистраль"],
        "metro": ["Красный проспект", "Площадь Ленина", "Заельцовская", "Речной вокзал"],
    },
]

ROOMS_WEIGHTS = [(0, 0.08), (1, 0.32), (2, 0.36), (3, 0.18), (4, 0.06)]
AREA_RANGES = {
    0: (20.0, 32.0),
    1: (30.0, 45.0),
    2: (42.0, 68.0),
    3: (60.0, 95.0),
    4: (85.0, 130.0),
}
FLOORS_CHOICES = [5, 9, 10, 12, 14, 16, 17, 22, 25]

REPAIR_VARIANTS = [
    "Сделан качественный ремонт, заезжать можно сразу",
    "Косметический ремонт, санузел отдельный",
    "Дизайнерский ремонт, встроенная техника остаётся",
    "Требуется косметический ремонт, цена уже снижена",
    "Евроремонт, новая сантехника и натяжные потолки",
]
EXTRA_VARIANTS = [
    "Балкон застеклён, есть кладовая",
    "Панорамные окна, вид на город",
    "Закрытый двор, консьерж, есть парковка",
    "Рядом школа, детский сад и парк",
    "Тихий зелёный двор, дом после капремонта",
]


def rooms_text(rooms: int) -> str:
    """Текст комнатности в формате domclick."""
    return "Студия" if rooms == 0 else f"{rooms}-комн. квартира"


def rooms_sentence(rooms: int) -> str:
    """Комнатность словами — для описания объявления."""
    return {
        0: "Светлая студия",
        1: "Однокомнатная квартира",
        2: "Двухкомнатная квартира",
        3: "Трёхкомнатная квартира",
        4: "Просторная четырёхкомнатная квартира",
    }[rooms]


def format_area(area: float) -> str:
    """50.5 -> '50,5 м²' (как в выгрузке)."""
    return f"{area:.1f}".replace(".", ",") + " м²"


def format_price(price: int) -> str:
    """12 000 000 ₽ — разряды через пробел, как на сайте."""
    return f"{price:,}".replace(",", " ") + " ₽"


def pick_rooms(rnd: random.Random) -> int:
    """Комнатность по заданным весам (студии и 4+ комнат меньше)."""
    r = rnd.random()
    acc = 0.0
    for rooms, weight in ROOMS_WEIGHTS:
        acc += weight
        if r <= acc:
            return rooms
    return 2


def build_listing(rnd: random.Random, listing_id: int, city: dict) -> list:
    """Собирает одну строку выгрузки (список ячеек в порядке HEADER)."""
    rooms = pick_rooms(rnd)
    low, high = AREA_RANGES[rooms]
    area = round(rnd.uniform(low, high), 1)
    floors_count = rnd.choice(FLOORS_CHOICES)
    floor = rnd.randint(1, floors_count)

    price = area * rnd.uniform(*city["price_m2"])
    if floor == 1:
        price *= 0.96
    if floor == floors_count:
        price *= 0.98
    if rooms >= 3:
        price += 500_000
    price = int(round(price * rnd.uniform(0.92, 1.08), -4))

    street = rnd.choice(city["streets"])
    metro = rnd.choice(city["metro"])
    walk = rnd.choice([5, 7, 10, 12, 15, 20])
    description = (
        f"{rooms_sentence(rooms)} {format_area(area)} на {floor} этаже "
        f"{floors_count}-этажного дома.\\n{rnd.choice(REPAIR_VARIANTS)}.\\n"
        f"До метро {metro} — {walk} минут пешком. {rnd.choice(EXTRA_VARIANTS)}."
    )

    return [
        f"https://img.dmclk.ru/{listing_id}.jpg",
        "Квартира проверена",
        f"https://domclick.ru/card/sale__flat__{listing_id}",
        rooms_text(rooms),
        format_area(area),
        f"{floor}/{floors_count} эт.",
        f"{city['city']}, {street}, д. {rnd.randint(1, 120)}",
        f"{metro} ({walk} мин. пешком)",
        "Продажа",
        description,
        format_price(price),
    ]


def generate(out_dir: str = "data", files: int = 4, rows: int = 300, seed: int = 42) -> list[str]:
    """Создаёт `files` файлов по `rows` объявлений и возвращает список путей."""
    rnd = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    written = []
    next_id = 100_001
    duplicates_pool: list[list] = []

    for file_idx in range(files):
        city = CITIES[file_idx % len(CITIES)]
        path = os.path.join(out_dir, f"domclick_{city['city'].lower().replace(' ', '_')}.xlsx")
        data = [HEADER]
        for _ in range(rows):
            if duplicates_pool and rnd.random() < 0.03:
                # ~3 % дублей между файлами: так проверяется дедупликация по id
                data.append(list(rnd.choice(duplicates_pool)))
                continue
            row = build_listing(rnd, next_id, city)
            next_id += 1
            duplicates_pool.append(row)
            data.append(row)
        pd.DataFrame(data).to_excel(path, header=False, index=False)
        written.append(path)
        print(f"  → {path}")

    print(f"Готово: {len(written)} файлов по {rows} строк в '{out_dir}'")
    return written


def main() -> None:
    # На Windows консоль по умолчанию cp1251 — иначе падаем на стрелках в print()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Генерация синтетических выгрузок domclick")
    parser.add_argument("--out", default="data", help="Папка для xlsx-файлов")
    parser.add_argument("--files", type=int, default=4, help="Сколько файлов создать")
    parser.add_argument("--rows", type=int, default=300, help="Строк объявлений в файле")
    parser.add_argument("--seed", type=int, default=42, help="Seed генератора")
    args = parser.parse_args()
    generate(out_dir=args.out, files=args.files, rows=args.rows, seed=args.seed)


if __name__ == "__main__":
    main()
