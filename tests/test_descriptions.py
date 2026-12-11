"""Тесты сборки базы описаний объявлений (extract_descriptions.py)."""

import sqlite3

import extract_descriptions as ed


def test_flatten_removes_escaped_newlines():
    assert ed.flatten("первая строка\\nвторая") == "первая строка\nвторая"
    assert ed.flatten("  много   пробелов  ") == "много пробелов"
    assert ed.flatten(None) == ""


def test_parse_city_from_address():
    assert ed.parse_city("Москва, ул. Тверская, д. 5") == "Москва"
    assert ed.parse_city("") is None


def test_build_title_from_numbers():
    title = ed.build_title({"rooms": 2, "area": 54.3, "floor": 7, "total_floors": 12})
    assert title == "2-комн. · 54,3 м² · 7/12 эт."


def test_build_title_for_studio():
    assert ed.build_title({"rooms": 0, "area": 24.0, "floor": None, "total_floors": None}) == (
        "Студия · 24,0 м²"
    )


def test_write_and_read_listings(tmp_path):
    db_path = tmp_path / "listings.db"
    listings = [
        {
            "id": "1",
            "url": "https://domclick.ru/card/sale__flat__1",
            "title": "2-комн. · 54,3 м²",
            "description": "Двухкомнатная квартира с ремонтом",
            "price": 9_900_000,
            "rooms": 2,
            "area": 54.3,
            "floor": 7,
            "total_floors": 12,
            "address": "Москва, ул. Тверская, д. 5",
            "metro": "Тверская (5 мин. пешком)",
            "city": "Москва",
            "source_file": "domclick_москва.xlsx",
        }
    ]

    assert ed.write_db(listings, str(db_path)) == 1

    connection = sqlite3.connect(db_path)
    row = connection.execute("SELECT id, city, price FROM listings").fetchone()
    connection.close()
    assert row == ("1", "Москва", 9_900_000)


def test_write_db_is_idempotent(tmp_path):
    db_path = tmp_path / "listings.db"
    listing = {
        "id": "1", "url": "u", "title": "t", "description": "d", "price": 1,
        "rooms": 1, "area": 30.0, "floor": 1, "total_floors": 5,
        "address": "Москва", "metro": None, "city": "Москва", "source_file": "a.xlsx",
    }

    ed.write_db([listing], str(db_path))
    ed.write_db([listing], str(db_path))

    connection = sqlite3.connect(db_path)
    count = connection.execute("SELECT COUNT(*) FROM listings").fetchone()[0]
    connection.close()
    assert count == 1
