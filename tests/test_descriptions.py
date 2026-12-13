"""Тесты сборки базы описаний объявлений (extract_descriptions.py)."""

import sqlite3

import pytest

import extract_descriptions as ed


def sample_listing(**overrides):
    """Объявление в том виде, в каком его отдаёт row_to_listing()."""
    listing = {
        "id": "1",
        "url": "https://domclick.ru/card/sale__flat__1",
        "title": "2-комн. · 54,3 м² · 7/12 эт.",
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
    listing.update(overrides)
    return listing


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


def test_document_text_contains_key_fields():
    text = ed.document_text(sample_listing())

    assert text.startswith("2-комн. · 54,3 м² · 7/12 эт.")
    assert "Адрес: Москва, ул. Тверская, д. 5" in text
    assert "Метро: Тверская (5 мин. пешком)" in text
    assert "Цена: 9900000 ₽" in text
    assert text.endswith("Двухкомнатная квартира с ремонтом")


def test_pack_and_unpack_vector_roundtrip():
    vector = [0.5, -1.25, 3.0]
    blob = ed.pack_vector(vector)

    assert len(blob) == 3 * 4  # float32
    assert ed.unpack_vector(blob) == pytest.approx(vector)


def test_write_db_stores_content(tmp_path):
    db_path = tmp_path / "listings.db"

    ed.write_db([sample_listing()], str(db_path))

    connection = sqlite3.connect(db_path)
    content = connection.execute("SELECT content FROM listings WHERE id = '1'").fetchone()[0]
    connection.close()
    assert "Двухкомнатная квартира с ремонтом" in content


def test_write_embeddings_stores_vectors(tmp_path):
    db_path = tmp_path / "listings.db"
    ed.write_db([sample_listing()], str(db_path))

    saved = ed.write_embeddings(
        str(db_path), {"1": [0.1, 0.2, 0.3], "нет-такого-id": [1.0]}, model="nomic-embed-text"
    )

    connection = sqlite3.connect(db_path)
    model, dim, blob = connection.execute("SELECT model, dim, vector FROM embeddings").fetchone()
    meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
    connection.close()

    assert saved == 1  # вектор незнакомого объявления отброшен
    assert (model, dim) == ("nomic-embed-text", 3)
    assert ed.unpack_vector(blob) == pytest.approx([0.1, 0.2, 0.3])
    assert meta["embedding_model"] == "nomic-embed-text"
    assert meta["embedded_count"] == "1"


def test_embed_listings_vectorizes_each_listing(monkeypatch):
    """embed_listings отдаёт эмбеддеру все объявления и возвращает {id: вектор}."""
    haystack = pytest.importorskip("haystack")
    calls = {}

    class FakeEmbedder:
        def run(self, documents):
            calls["ids"] = [doc.meta["id"] for doc in documents]
            return {
                "documents": [
                    haystack.Document(
                        content=doc.content, meta=doc.meta, embedding=[1.0, 0.0, 0.0]
                    )
                    for doc in documents
                ]
            }

    monkeypatch.setattr(ed, "_make_embedder", lambda model, url: FakeEmbedder())

    vectors = ed.embed_listings(
        [sample_listing(), sample_listing(id="2")], "nomic-embed-text", "http://localhost:11434"
    )

    assert calls["ids"] == ["1", "2"]
    assert vectors == {"1": [1.0, 0.0, 0.0], "2": [1.0, 0.0, 0.0]}


def test_embed_listings_reports_ollama_problem(monkeypatch):
    """Недоступный Ollama превращается в RuntimeError с подсказкой, а не в стектрейс."""
    pytest.importorskip("haystack")

    class BrokenEmbedder:
        def run(self, documents):
            raise ConnectionError("connection refused")

    monkeypatch.setattr(ed, "_make_embedder", lambda model, url: BrokenEmbedder())

    with pytest.raises(RuntimeError, match="Ollama"):
        ed.embed_listings([sample_listing()], "nomic-embed-text", "http://localhost:11434")
