"""Тесты извлечения признаков из выгрузок domclick (preprocess.py)."""

import pandas as pd

from preprocess import (
    build_train_features,
    extract_features_from_text,
    extract_id_from_url,
    find_id_column,
)


def test_extract_id_from_card_url():
    url = "https://domclick.ru/card/sale__flat__123456789"
    assert extract_id_from_url(url) == "123456789"


def test_extract_id_from_short_url():
    assert extract_id_from_url("https://domclick.ru/card/sale__room__42") == "42"


def test_extract_id_returns_none_for_junk():
    assert extract_id_from_url("не ссылка") is None
    assert extract_id_from_url(None) is None


def test_extract_features_from_row_text():
    text = "2-комн. квартира, 54,3 м², 7/12 эт., 12 500 000 ₽"
    features = extract_features_from_text(text)

    assert features["rooms"] == 2
    assert features["area"] == 54.3
    assert features["floor"] == 7
    assert features["total_floors"] == 12
    assert features["price"] == 12_500_000


def test_extract_studio_features():
    features = extract_features_from_text("Студия, 24 м², 3/9 эт., 4 100 000 ₽")

    assert features["rooms"] == 0
    assert features["area"] == 24.0


def test_extract_features_from_empty_text():
    features = extract_features_from_text(None)

    assert features["rooms"] is None
    assert features["price"] is None


def test_find_id_column_by_header():
    df = pd.DataFrame([
        ["sNO6x href", "s6KKu", "s7NDB"],
        ["https://domclick.ru/card/sale__flat__1", "2-комн. 54 м²", "7/12 эт."],
    ])

    assert find_id_column(df) == 0


def test_find_id_column_by_values():
    df = pd.DataFrame([
        ["цена", "ссылка"],
        ["10 000 000 ₽", "https://domclick.ru/card/sale__flat__1"],
        ["11 000 000 ₽", "https://domclick.ru/card/sale__flat__2"],
    ])

    assert find_id_column(df) == 1


def test_build_train_features_creates_seven_features():
    raw = pd.DataFrame({
        "id": ["1", "2", "3"],
        "rooms": [1, 2, 5],
        "area": [30.0, 54.5, 120.0],
        "floor": [1, 7, 10],
        "total_floors": [9, 12, 10],
        "price": [5_000_000, 9_900_000, 30_000_000],
        "source_file": ["a.xlsx"] * 3,
    })

    features = build_train_features(raw)

    assert list(features.columns) == [
        "id",
        "total_meters",
        "floors_count",
        "rooms_1",
        "rooms_2",
        "rooms_3",
        "first_floor",
        "last_floor",
        "price",
        "source_file",
    ]
    assert len(features) == 3
    assert features["rooms_1"].tolist() == [1, 0, 0]
    assert features["rooms_2"].tolist() == [0, 1, 0]
    assert features["rooms_3"].tolist() == [0, 0, 1]
    assert bool(features["first_floor"].iloc[0]) is True
    assert bool(features["last_floor"].iloc[2]) is True


def test_build_train_features_drops_broken_rows():
    raw = pd.DataFrame({
        "id": ["1", "2"],
        "rooms": [1, None],
        "area": [30.0, None],
        "floor": [1, None],
        "total_floors": [9, None],
        "price": [5_000_000, 7_000_000],
        "source_file": ["a.xlsx", "a.xlsx"],
    })

    features = build_train_features(raw)

    assert len(features) == 1
    assert features["id"].tolist() == ["1"]
