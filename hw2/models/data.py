"""Потоковое чтение архива Дзена и воспроизводимый протокол оценки."""

from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import gzip
from heapq import heappush, heapreplace
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    train: pd.DataFrame
    test: pd.DataFrame
    train_popularity: Counter
    train_ratings: Counter
    train_lengths: list
    archive_sizes: dict
    test_positives: int


@contextmanager
def _csv_gzip(path, filename):
    csv.field_size_limit(16 * 1024 * 1024)
    if path.is_dir():
        nested = path / "dzen_dataset"
        directory = nested if nested.is_dir() else path
        with gzip.open(directory / filename, "rt", encoding="utf-8", newline="") as stream:
            yield csv.DictReader(stream)
    else:
        with ZipFile(path) as archive:
            members = [name for name in archive.namelist() if Path(name).name == filename]
            member, = members
            with gzip.open(archive.open(member), "rt", encoding="utf-8", newline="") as stream:
                yield csv.DictReader(stream)


def _rating_dict(field):
    # В CSV оценки записаны как литералы словаря со строковыми числовыми ключами.
    return json.loads(field.replace("'", '"'))


def _rating_arrays(ratings):
    return (
        np.fromiter(ratings.keys(), dtype=np.int64, count=len(ratings)),
        np.fromiter(ratings.values(), dtype=np.int8, count=len(ratings)),
    )


def _sample_frame(entries, index):
    parts = [(row[1], *row[index]) for row in entries]
    return pd.DataFrame({
        "user": np.repeat(np.array([user for user, _, _ in parts], dtype=np.int64),
                          [len(items) for _, items, _ in parts]),
        "item": np.concatenate([items for _, items, _ in parts]),
        "rating": np.concatenate([ratings for _, _, ratings in parts]),
    })


def load_dataset(path: Path, seed: int, max_users: int, min_train_events: int) -> Dataset:
    """Равномерная подвыборка по train, полный подсчёт объёмов за один проход."""
    rng = np.random.default_rng(seed)
    train_popularity, train_ratings = Counter(), Counter()
    seen_users, test_items = set(), set()
    train_lengths, sample = [], []
    test_users = test_events = test_positives = 0

    with _csv_gzip(path, "user_ratings.gz") as rows:
        for row in rows:
            user = int(row["userId"])
            if user in seen_users:
                raise ValueError(f"Повтор строки с пользователем {user}")
            seen_users.add(user)
            train = _rating_dict(row["trainRatings"])
            train_lengths.append(len(train))
            train_popularity.update(train.keys())
            train_ratings.update(train.values())

            # Рейтинг приоритета зависит только от seed и порядка строк.
            priority = rng.random()
            eligible = len(train) >= min_train_events
            retain = eligible and (len(sample) < max_users or -priority > sample[0][0])

            test = _rating_dict(row["testRatings"])
            test_users += bool(test)
            test_items.update(test.keys())
            test_events += len(test)
            test_positives += sum(value == 1 for value in test.values())
            if retain:
                entry = (-priority, user, _rating_arrays(train), _rating_arrays(test))
                if len(sample) < max_users:
                    heappush(sample, entry)
                else:
                    heapreplace(sample, entry)

    if not sample:
        raise ValueError("Нет пользователей с требуемым числом trainRatings")
    sample.sort(key=lambda row: row[1])
    sizes = {
        "Train архива": [sum(length > 0 for length in train_lengths),
                          len(train_popularity), sum(train_lengths)],
        "Тест архива": [test_users, len(test_items), test_events],
        "Весь архив": [len(seen_users), len(test_items | train_popularity.keys()),
                       sum(train_lengths) + test_events],
    }
    return Dataset(
        _sample_frame(sample, 2), _sample_frame(sample, 3), train_popularity,
        train_ratings, train_lengths, sizes, test_positives,
    )


def load_catalog_meta(path: Path, catalog: pd.Index):
    """Читает все метаданные, сохраняя текст только для доступного каталога."""
    wanted = set(catalog)
    retained = {}
    seen = set()
    with _csv_gzip(path, "item_meta.gz") as rows:
        for row in rows:
            item = int(row["itemId"])
            seen.add(item)
            if item in wanted:
                retained[item] = (row["title"], row["content"][:512])
    meta = pd.DataFrame.from_dict(retained, orient="index", columns=["title", "description"])
    meta = meta.reindex(catalog, fill_value="").reset_index()
    return meta, len(seen)


def split_train(train, seed):
    """60/20/20 внутри пользователя, с минимумом по одному примеру в каждом holdout."""
    train = train.sort_values(["user", "item"])
    rng = np.random.default_rng(seed)
    history, fit, validation = [], [], []
    has_time = "timestamp" in train and train["timestamp"].notna().any()
    if has_time and train["timestamp"].isna().any():
        raise ValueError("Для хронологического разбиения нужны метки всех trainRatings")
    if has_time:
        numeric_time = pd.to_numeric(train["timestamp"], errors="coerce")
        time = (
            numeric_time if numeric_time.notna().all()
            else pd.to_datetime(train["timestamp"], utc=True, format="mixed")
        )
        train = train.assign(timestamp=time)
    for _, rows in train.groupby("user", sort=False):
        if has_time:
            indices = rows.sort_values("timestamp", kind="stable").index.to_numpy()
        else:
            indices = rng.permutation(rows.index.to_numpy())
        heldout = max(1, len(indices) // 5)
        history.extend(indices[:-2 * heldout])
        fit.extend(indices[-2 * heldout:-heldout])
        validation.extend(indices[-heldout:])
    return (train.loc[indices].copy() for indices in (history, fit, validation))


def make_catalog(history, min_likes, max_items):
    likes = history.loc[history["rating"] == 1, "item"].value_counts()
    eligible = likes[likes >= min_likes].index.to_list()
    eligible.sort(key=lambda item: (-likes[item], item))
    return pd.Index(eligible[:max_items], name="item")


def encode_items(frame, catalog):
    """Артикулы вне каталога сохраняют код −1 для аудита потерь."""
    result = frame.copy()
    result["code"] = catalog.get_indexer(frame["item"])
    return result


def known_profiles(frame, max_anchors):
    """Опорные лайки в порядке истории и все известные объекты для исключения."""
    profiles = {}
    for user, rows in frame.groupby("user", sort=False):
        known = set(rows.loc[rows["code"] >= 0, "code"].to_list())
        liked = rows.loc[(rows["rating"] == 1) & (rows["code"] >= 0), "code"]
        profiles[user] = (liked.to_numpy(dtype=np.int32)[-max_anchors:], known)
    return profiles


def target_sets(frame, profiles):
    """Взаимоисключающие причины отсева пользователей и положительных целей."""
    audit = Counter()
    targets = {}
    for user, rows in frame.groupby("user", sort=False):
        audit["Пользователи в части оценки"] += 1
        positives = rows.loc[rows["rating"] == 1]
        audit["Цели с оценкой 1"] += len(positives)
        if positives.empty:
            audit["Пользователи без оценок 1"] += 1
            continue
        _, known = profiles.get(user, ((), set()))
        in_catalog = positives.loc[positives["code"] >= 0, "code"]
        audit["Цели вне каталога"] += len(positives) - len(in_catalog)
        allowed = set(in_catalog) - known
        audit["Уже известные цели"] += len(in_catalog) - len(allowed)
        if not allowed:
            audit["Пользователи без допустимых целей"] += 1
            continue
        targets[user] = allowed
        audit["Допустимые цели"] += len(allowed)
        audit["Пользователи в сравнении"] += 1
    assert audit["Цели с оценкой 1"] == sum(
        audit[key] for key in ("Цели вне каталога", "Уже известные цели", "Допустимые цели")
    )
    return targets, audit
