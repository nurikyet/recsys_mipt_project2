"""Финальный бустинг на объединённых кандидатах пользователя."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from scipy import sparse
from sklearn.preprocessing import normalize

from .ranking import candidate_pools, evaluate_topk


PAIR_SCORES = ("relevance", "attractiveness", "graph_score", "char_cosine")
ITEM_FEATURES = ("candidate_likes", "candidate_like_rate")
AGGREGATES = [
    *[f"{score}_{stat}" for score in PAIR_SCORES for stat in ("max", "mean")],
    "anchor_count", "anchor_share", "generation_max", "generation_sum", *ITEM_FEATURES,
]
NEIGHBOR_FEATURES = ["neighbor_likes", "neighbor_views", "neighbor_like_rate"]


class HistoryNeighbors:
    """Сходство пользователей по лайкам и отклик соседей из истории."""

    def __init__(self, history, catalog_size, limit):
        rows = history.loc[(history["code"] >= 0) & history["rating"].isin([0, 1])]
        user_indices, users = pd.factorize(rows["user"])
        positive = rows["rating"].to_numpy() == 1
        items = rows["code"].to_numpy()
        shape = (len(users), catalog_size)
        self.user_index = {user: index for index, user in enumerate(users)}
        self.limit = limit
        self.views = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (user_indices, items)), shape=shape,
        )
        self.likes = sparse.csr_matrix(
            (np.ones(positive.sum(), dtype=np.float32), (user_indices[positive], items[positive])),
            shape=shape,
        )
        degrees = np.asarray(self.likes.sum(axis=0)).ravel()
        self.item_weight = 1 / np.sqrt(np.maximum(degrees, 1))
        weighted = self.likes.multiply(self.item_weight).tocsr()
        self.users_by_item = normalize(weighted).T.tocsr()

    def score(self, user, anchors, candidates, prior):
        weights = self.item_weight[anchors]
        similarity = (weights @ self.users_by_item[anchors]) / np.linalg.norm(weights)
        own = self.user_index.get(user)
        if own is not None:
            similarity[own] = 0
        neighbors = np.flatnonzero(similarity > 0)
        order = np.lexsort((neighbors, -similarity[neighbors]))[:self.limit]
        neighbors = neighbors[order]
        weights = similarity[neighbors]
        likes = weights @ self.likes[neighbors][:, candidates]
        views = weights @ self.views[neighbors][:, candidates]
        return likes, views, (likes + 2 * prior) / (views + 2)


def user_candidates(profiles, lists, pairs, neighbor_model, limit):
    """Одна строка признаков на каждого кандидата из общего пула."""
    score_arrays = {name: pairs[name].to_numpy() for name in PAIR_SCORES}
    generation = pairs["generation"].to_numpy()
    item_features = pairs.drop_duplicates("candidate").set_index("candidate")[list(ITEM_FEATURES)]
    chunks = []
    for user, indices, ids, inverse, priority, pool in candidate_pools(profiles, lists, pairs, limit):
        anchors, _ = profiles[user]
        items = ids[pool]
        count = np.bincount(inverse, minlength=len(ids))
        features = {}
        for score, values in score_arrays.items():
            observations = values[indices]
            best = np.full(len(ids), -np.inf)
            np.maximum.at(best, inverse, observations)
            features[f"{score}_max"] = best[pool]
            total = np.bincount(inverse, weights=observations, minlength=len(ids))
            features[f"{score}_mean"] = (total / count)[pool]
        features["anchor_count"] = count[pool]
        features["anchor_share"] = count[pool] / len(anchors)
        features["generation_max"] = priority[pool]
        features["generation_sum"] = np.bincount(
            inverse, weights=generation[indices], minlength=len(ids),
        )[pool]
        for name, values in item_features.loc[items].items():
            features[name] = values.to_numpy()
        evidence = neighbor_model.score(user, anchors, items, features["candidate_like_rate"])
        features.update(zip(NEIGHBOR_FEATURES, evidence))
        values = [np.full(len(items), user, dtype=np.int64), items]
        values.extend(np.asarray(features[name], dtype=np.float32) for name in AGGREGATES + NEIGHBOR_FEATURES)
        chunks.append(np.rec.fromarrays(values, names=["user", "candidate", *AGGREGATES, *NEIGHBOR_FEATURES]))
    return pd.DataFrame.from_records(np.concatenate(chunks))


def user_training_examples(candidates, feedback):
    """Берём фактические оценки 0 и 1 у кандидатов выделенной части train."""
    labels = feedback.loc[
        (feedback["code"] >= 0) & feedback["rating"].isin([0, 1]), ["user", "code", "rating"]
    ].rename(columns={"code": "candidate"})
    labelled = candidates.merge(labels, on=["user", "candidate"], validate="one_to_one")
    count = labelled.groupby("user")["rating"].transform("size")
    positive = labelled.groupby("user")["rating"].transform("sum")
    return labelled.loc[(positive > 0) & (positive < count)].sort_values(["user", "candidate"])


def _rank_positions(candidates, score):
    users = candidates["user"].to_numpy()
    items = candidates["candidate"].to_numpy()
    ordered = np.lexsort((items, -np.asarray(score), users))
    user_order = users[ordered]
    starts = np.flatnonzero(np.r_[True, user_order[1:] != user_order[:-1]])
    sizes = np.diff(np.r_[starts, len(ordered)])
    position = np.empty(len(ordered), dtype=np.int32)
    position[ordered] = np.arange(len(ordered)) - np.repeat(starts, sizes)
    return position


def _topk(candidates, score, users, k):
    indices = np.flatnonzero(_rank_positions(candidates, score) < k)
    selected = candidates.iloc[indices][["user", "candidate"]].copy()
    selected["score"] = np.asarray(score)[indices]
    selected = selected.sort_values(["user", "score", "candidate"], ascending=[True, False, True])
    result = {user: [] for user in users}
    result.update(selected.groupby("user", sort=False)["candidate"].agg(list).to_dict())
    return result


def _mix_scores(candidates, score, relevance_weight):
    if relevance_weight == 0:
        return score
    relevance_rank = _rank_positions(candidates, candidates["relevance_max"])
    model_rank = _rank_positions(candidates, score)
    return (1 - relevance_weight) / (10 + model_rank) + relevance_weight / (10 + relevance_rank)


def _predict(model, candidates, features, rounds):
    return model.predict(candidates[features], raw_score=True, num_iteration=rounds)


def tune_user_ranker(training, validation, targets, seed, k):
    """Подбор функции потерь, признаков, деревьев и доли RRF только по validation."""
    if training.empty:
        raise ValueError("Нет обучающих пользователей с оценками обоих классов в пуле")
    validation = validation.loc[validation["user"].isin(targets)].reset_index(drop=True)
    records, winner = [], None
    best_value = -np.inf
    settings = [
        ("LambdaRank", AGGREGATES),
        ("LambdaRank", AGGREGATES + NEIGHBOR_FEATURES),
        ("Binary", AGGREGATES + NEIGHBOR_FEATURES),
    ]
    for objective, features in settings:
        params = dict(
            learning_rate=0.05, n_estimators=120, num_leaves=15, min_child_samples=80,
            random_state=seed, n_jobs=4, deterministic=True, force_col_wise=True, verbosity=-1,
        )
        if objective == "LambdaRank":
            groups = training.groupby("user", sort=False).size().to_numpy()
            model = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=k, **params)
            model.fit(training[features], training["rating"], group=groups)
        else:
            model = LGBMClassifier(**params)
            model.fit(training[features], training["rating"])
        for rounds in (40, 120):
            raw = _predict(model, validation, features, rounds)
            for weight in (0.0, 0.35):
                score = _mix_scores(validation, raw, weight)
                recommendations = _topk(validation, score, targets, k)
                quality = evaluate_topk(recommendations, targets, k)
                records.append({
                    "Функция потерь": objective, "Признаки соседей": len(features) > len(AGGREGATES),
                    "Деревья": rounds, "Вес релевантности в RRF": weight, **quality,
                })
                value = quality[f"NDCG@{k}"]
                if value > best_value:
                    best_value = value
                    winner = (model, features, rounds, weight)
    return winner, pd.DataFrame(records)


def rank_user_candidates(candidates, users, selection, k):
    if candidates.empty:
        return {user: [] for user in users}
    model, features, rounds, weight = selection
    raw = _predict(model, candidates, features, rounds)
    return _topk(candidates, _mix_scores(candidates, raw, weight), users, k)
