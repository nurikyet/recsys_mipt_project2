"""Фильтр релевантности, обучение LambdaMART и сбор персональных списков."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker

from .candidates import PAIR_FEATURES


def fit_relevance(pairs, labels, folds, seed):
    training = (folds == 0) & (labels >= 0)
    model = LGBMClassifier(
        n_estimators=140, learning_rate=0.07, num_leaves=24, min_child_samples=80,
        class_weight="balanced", random_state=seed, n_jobs=4,
        deterministic=True, force_col_wise=True, verbosity=-1,
    )
    model.fit(pairs.loc[training, PAIR_FEATURES], labels[training])
    return model.predict_proba(pairs[PAIR_FEATURES])[:, 1]


def index_lists(pairs, accepted):
    rows = np.flatnonzero(accepted)
    anchors = pairs["anchor"].to_numpy()[rows]
    breaks = np.flatnonzero(anchors[1:] != anchors[:-1]) + 1
    if not len(rows):
        return {}
    return dict(zip(anchors[np.r_[0, breaks]], np.split(rows, breaks)))



def candidate_pools(profiles, lists, pairs, limit):
    """Один и тот же пул по RRF для всех способов финальной сортировки."""
    candidates = pairs["candidate"].to_numpy()
    generation = pairs["generation"].to_numpy()
    for user, (anchors, known) in profiles.items():
        rows = [lists[anchor] for anchor in anchors if anchor in lists]
        if not rows:
            continue
        indices = np.concatenate(rows)
        ids, inverse = np.unique(candidates[indices], return_inverse=True)
        priority = np.zeros(len(ids))
        np.maximum.at(priority, inverse, generation[indices])
        usable = np.fromiter((item not in known for item in ids), dtype=bool, count=len(ids))
        pool = np.flatnonzero(usable)
        pool = pool[np.lexsort((ids[pool], -priority[pool]))[:limit]]
        if len(pool):
            yield user, indices, ids, inverse, priority, pool


def recommend(profiles, lists, pairs, limit, scores, k=10):
    """Ранжирование общего пула по максимуму оценки опорных пар."""
    result = {user: {"пул": [], **{name: [] for name in scores}} for user in profiles}
    for user, indices, ids, inverse, _, pool in candidate_pools(profiles, lists, pairs, limit):
        ordered = {"пул": ids[pool].tolist()}
        for name, score in scores.items():
            maximum = np.full(len(ids), -np.inf)
            np.maximum.at(maximum, inverse, score[indices])
            order = np.lexsort((ids[pool], -maximum[pool]))[:k]
            ordered[name] = ids[pool[order]].tolist()
        result[user] = ordered
    return result


def recommend_popular(profiles, likes, k):
    codes = np.arange(len(likes))
    ordered = np.lexsort((codes, -likes)).tolist()
    result = {}
    for user, (_, known) in profiles.items():
        items = []
        for candidate in ordered:
            if candidate not in known:
                items.append(candidate)
                if len(items) == k:
                    break
        result[user] = items
    return result


def ndcg(binary_hits, total_positive, k):
    discount = 1 / np.log2(np.arange(2, k + 2))
    hits = np.asarray(binary_hits[:k])
    return float(hits @ discount[:len(hits)] / discount[:min(k, total_positive)].sum())


def mean_recall(recommendations, targets, key):
    return np.mean([
        len(target & set(recommendations[user][key])) / len(target)
        for user, target in targets.items()
    ])


def evaluate_topk(recommendations, targets, k):
    ndcgs, recalls, lengths = [], [], []
    missing = 0
    for user, positive in targets.items():
        items = recommendations[user][:k]
        hits = [item in positive for item in items]
        ndcgs.append(ndcg(hits, len(positive), k))
        recalls.append(sum(hits) / len(positive))
        lengths.append(len(items))
        missing += len(positive) - sum(hits)
    return {
        f"NDCG@{k}": np.mean(ndcgs), f"Recall@{k}": np.mean(recalls),
        "Средняя длина": np.mean(lengths), "Пропущенные цели": missing,
    }


def tune_filter(pairs, labels, folds, profiles, targets, limit, min_recall_ratio):
    scores = pairs["relevance"].to_numpy()
    valid = (folds == 1) & (labels >= 0)
    thresholds = [-np.inf, *np.unique(np.quantile(scores[valid], [0.05, 0.1, 0.2, 0.3, 0.45, 0.6]))]
    records = []
    profiles = {user: profiles[user] for user in targets}
    for cutoff in thresholds:
        accepted = scores >= cutoff
        calibration = valid & accepted
        lists = index_lists(pairs, accepted)
        recommendations = recommend(profiles, lists, pairs, limit, {})
        records.append({
            "Порог": cutoff, "Доля связанных пар": labels[calibration].mean(),
            f"Recall@{limit}": mean_recall(recommendations, targets, "пул"),
            "Доля оставшихся пар": accepted.mean(),
        })
    sweep = pd.DataFrame(records)
    recall = f"Recall@{limit}"
    feasible = sweep[sweep[recall] >= min_recall_ratio * sweep.loc[0, recall]]
    best = feasible.sort_values(
        ["Доля связанных пар", recall, "Доля оставшихся пар"], ascending=False,
    ).iloc[0]
    return best["Порог"], sweep


def make_group_examples(feedback, profiles, lists, pairs):
    """Группы (пользователь, опора) из оценённых кандидатов готового списка."""
    candidates = pairs["candidate"].to_numpy()
    indices, labels, group_sizes = [], [], []
    observed_groups = 0
    for user, rows in feedback.groupby("user", sort=False):
        if user not in profiles:
            continue
        anchors, known = profiles[user]
        positive = rows.loc[rows["rating"] == 1, "code"].to_numpy()
        negative = rows.loc[rows["rating"] == 0, "code"].to_numpy()
        for anchor in anchors:
            if anchor not in lists:
                continue
            available = lists[anchor]
            ids = candidates[available]
            unseen = np.fromiter((item not in known for item in ids), dtype=bool, count=len(ids))
            positives = available[unseen & np.isin(ids, positive)]
            negatives = available[unseen & np.isin(ids, negative)]
            observed_groups += bool(len(positives) or len(negatives))
            if len(positives) and len(negatives):
                indices.extend(np.concatenate([positives, negatives]))
                labels.extend([1] * len(positives) + [0] * len(negatives))
                group_sizes.append(len(positives) + len(negatives))
    return np.asarray(indices, dtype=int), np.asarray(labels, dtype=np.int8), group_sizes, observed_groups


def fit_attractiveness(pairs, examples, seed):
    indices, labels, groups, _ = examples
    if not groups:
        raise ValueError("Нет обучающих групп с положительными и отрицательными примерами")
    features = PAIR_FEATURES + ["relevance"]
    model = LGBMRanker(
        objective="lambdarank", lambdarank_truncation_level=10,
        n_estimators=160, learning_rate=0.05, num_leaves=24, min_child_samples=50,
        random_state=seed, n_jobs=4, deterministic=True, force_col_wise=True, verbosity=-1,
    )
    model.fit(pairs.iloc[indices][features], labels, group=groups)
    return model.predict(pairs[features])


def evaluate_groups(pairs, examples, name, k):
    indices, labels, groups, _ = examples
    if not groups:
        raise ValueError("Нет отложенных групп с обеими оценками")
    scores = pairs[name].to_numpy()[indices]
    candidates = pairs["candidate"].to_numpy()[indices]
    metrics = []
    start = 0
    for size in groups:
        batch = slice(start, start + size)
        order = np.lexsort((candidates[batch], -scores[batch]))
        truth = labels[batch]
        metrics.append(ndcg(truth[order], int(truth.sum()), k))
        start += size
    return float(np.mean(metrics))
