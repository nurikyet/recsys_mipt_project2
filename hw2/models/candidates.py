"""Два генератора i2i и признаки, которые можно вычислить до ранжирования."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


PAIR_FEATURES = [
    "graph_score", "content_cosine", "char_cosine",
    "anchor_likes", "candidate_likes", "candidate_like_rate", "length_ratio",
]


def _text_vectors(texts, analyzer, ngrams):
    return TfidfVectorizer(
        analyzer=analyzer, ngram_range=ngrams, sublinear_tf=True,
        max_features=80_000, dtype=np.float32,
    ).fit_transform(texts).tocsr()


def _embed(matrix, dimensions, seed):
    svd = TruncatedSVD(
        n_components=min(dimensions, matrix.shape[0] - 1, matrix.shape[1] - 1),
        n_iter=5, random_state=seed,
    )
    return normalize(svd.fit_transform(matrix))


def _top_scores(scores, limit, ids=None):
    if ids is None:
        ids = np.arange(len(scores), dtype=np.int32)
    order = np.lexsort((ids, -scores))[:limit]
    return ids[order]


def _content_neighbors(vectors, limit, cells, probes, seed):
    """IVF-Flat: поиск по ближайшим центроидам с точным cosine внутри ячеек."""
    clusters = MiniBatchKMeans(
        n_clusters=min(cells, max(1, len(vectors) // 20)),
        batch_size=1024, n_init=3, random_state=seed,
    ).fit(vectors)
    buckets = [
        np.flatnonzero(clusters.labels_ == label) for label in range(clusters.n_clusters)
    ]
    centroid_scores = vectors @ normalize(clusters.cluster_centers_).T
    neighbors = []
    for anchor, scores in enumerate(centroid_scores):
        if not vectors[anchor].any():
            neighbors.append(np.array([], dtype=np.int32))
            continue
        selected = _top_scores(scores, probes)
        pool = np.concatenate([buckets[label] for label in selected])
        pool = pool[pool != anchor]
        similarities = vectors[pool] @ vectors[anchor]
        usable = similarities > 0
        neighbors.append(_top_scores(similarities[usable], limit, pool[usable]))
    return neighbors


def _graph_matrices(history, n_items):
    likes = history.loc[(history["code"] >= 0) & (history["rating"] == 1)]
    users, _ = pd.factorize(likes["user"])
    edges = sparse.csr_matrix(
        (np.ones(len(likes), dtype=np.float32), (users, likes["code"])),
        shape=(len(np.unique(users)), n_items),
    )
    degrees = np.asarray(edges.sum(axis=0)).ravel()
    item_to_user = normalize(edges.T.tocsr(), norm="l1")
    user_to_item = normalize(edges, norm="l1")
    return item_to_user, user_to_item, degrees


def build_pairs(
    meta, history, *, seed, graph_k, content_k, embedding_dim, ivf_cells, ivf_probes,
    beta, graph_batch=128,
):
    """Объединение top-k RP3β и IVF по reciprocal rank fusion."""
    if len(meta) < 3:
        raise ValueError("Для построения i2i требуется хотя бы три объекта в каталоге")
    titles = meta["title"].to_numpy()
    descriptions = meta["description"].str.slice(0, 512).to_numpy()
    texts = np.char.strip(np.char.add(np.char.add(titles.astype(str), " "), descriptions.astype(str)))
    chars = _text_vectors(texts, "char_wb", (3, 5))
    vectors = _embed(chars, embedding_dim, seed)
    neighbors = _content_neighbors(vectors, content_k, ivf_cells, ivf_probes, seed)
    item_to_user, user_to_item, degrees = _graph_matrices(history, len(meta))
    penalty = np.maximum(1, degrees) ** -beta
    parts = []
    for start in range(0, len(meta), graph_batch):
        end = min(start + graph_batch, len(meta))
        graph = ((item_to_user[start:end] @ user_to_item).multiply(penalty)).tocsr()
        for row, anchor in enumerate(range(start, end)):
            edge = graph.getrow(row)
            valid = edge.indices != anchor
            graph_neighbors = _top_scores(edge.data[valid], graph_k, edge.indices[valid])
            ids = np.union1d(graph_neighbors, neighbors[anchor])
            if not len(ids):
                continue
            rrf = np.zeros(len(ids), dtype=np.float32)
            for retrieval in (graph_neighbors, neighbors[anchor]):
                rrf[np.searchsorted(ids, retrieval)] += 1 / (10 + np.arange(1, len(retrieval) + 1))
            parts.append(
                np.rec.fromarrays(
                    [np.full(len(ids), anchor, dtype=np.int32), ids.astype(np.int32),
                     rrf, edge[:, ids].toarray().ravel()],
                    names=["anchor", "candidate", "generation", "graph_score"],
                )
            )
    pairs = pd.DataFrame.from_records(np.concatenate(parts))
    anchor = pairs["anchor"].to_numpy()
    candidate = pairs["candidate"].to_numpy()
    lengths = np.maximum(1, np.char.str_len(texts))
    total = np.bincount(history.loc[history["code"] >= 0, "code"], minlength=len(meta))
    history_prior = degrees.sum() / max(1, total.sum())
    pairs["anchor_likes"] = degrees[anchor]
    pairs["candidate_likes"] = degrees[candidate]
    pairs["candidate_like_rate"] = ((degrees + 5 * history_prior) / (total + 5))[candidate]
    pairs["length_ratio"] = (
        np.minimum(lengths[anchor], lengths[candidate])
        / np.maximum(lengths[anchor], lengths[candidate])
    ).astype(np.float32)

    content, cosine = [], []
    for start in range(0, len(pairs), 20_000):
        left = anchor[start:start + 20_000]
        right = candidate[start:start + 20_000]
        content.append(np.einsum("ij,ij->i", vectors[left], vectors[right]))
        cosine.append(np.asarray(chars[left].multiply(chars[right]).sum(axis=1)).ravel())
    pairs["content_cosine"] = np.concatenate(content)
    pairs["char_cosine"] = np.concatenate(cosine)
    return pairs, degrees


def weak_relevance_labels(pairs, meta, seed, semantic_dim=96):
    """Слабая разметка по словарному TF-IDF и текстовому энкодеру LSA."""
    texts = (meta["title"] + " " + meta["description"].str.slice(0, 512)).str.strip()
    words = _text_vectors(texts, "word", (1, 2))
    vectors = _embed(words, semantic_dim, seed)
    labelled = texts.str.len().to_numpy() > 0
    parts = []
    for start in range(0, len(pairs), 20_000):
        batch = pairs.iloc[start:start + 20_000]
        left, right = batch["anchor"].to_numpy(), batch["candidate"].to_numpy()
        lex = np.asarray(words[left].multiply(words[right]).sum(axis=1)).ravel()
        semantic = np.einsum("ij,ij->i", vectors[left], vectors[right])
        valid = labelled[left] & labelled[right]
        positive = (lex >= 0.28) | ((lex >= 0.06) & (semantic >= 0.53))
        parts.append(np.where(valid, positive.astype(np.int8), -1))
    return np.concatenate(parts)


def pair_folds(pairs, n_items, seed):
    """Обе ориентации пары попадают в одну выборку."""
    left, right = pairs["anchor"].to_numpy(), pairs["candidate"].to_numpy()
    key = np.minimum(left, right).astype(np.int64) * n_items + np.maximum(left, right)
    keys, inverse = np.unique(key, return_inverse=True)
    split = np.random.default_rng(seed).choice(3, size=len(keys), p=[0.6, 0.2, 0.2])
    return split[inverse]
