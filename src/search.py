"""Общие функции поиска: BM25, векторный (e5 + Chroma), гибрид (взвешенный RRF) и метрики.

Используется скриптами 2_tune_hybrid.py, 3_make_triplets.py, 4_train_reranker.py, 6_evaluate.py
(и потом веб-приложением).
"""
import json
import os
import re

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import numpy as np
import pandas as pd

E5_MODEL = "intfloat/multilingual-e5-small"
E5_LOCAL = "models/e5"   # копия для Docker (save_encoder.py); если её нет — модель из кэша HuggingFace
DB_PATH = "index/chroma"
COLLECTION = "chunks"
HYBRID_CONFIG = "models/hybrid_config.json"
K_CANDIDATES = 100


def tokenize(text):
    return re.findall(r"\w+", str(text).lower())


def load_questions(path):
    with open(path, encoding="utf-8") as f:
        return [q for q in json.load(f) if q["relevant"]]


class Retriever:
    """Загружает фрагменты, BM25 и векторную базу один раз; дальше ищет быстро."""

    def __init__(self, chunks_path="data/chunks.csv"):
        import chromadb
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        self.chunks = pd.read_csv(chunks_path, dtype={"chunk_id": str, "doc_id": str})
        self.ids = self.chunks["chunk_id"].tolist()
        self.text = dict(zip(self.ids, self.chunks["text"].astype(str)))
        self.bm25 = BM25Okapi([tokenize(t) for t in self.chunks["text"]])
        self.model = SentenceTransformer(E5_LOCAL if os.path.exists(f"{E5_LOCAL}/modules.json") else E5_MODEL,
                                         device="cpu")
        self.col = chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)
        if self.col.count() != len(self.chunks):
            raise SystemExit(f"В базе {self.col.count()} записей, а фрагментов {len(self.chunks)} — "
                             f"пересоберите индекс 1_build_index.py")
        self.search_dense("warm up")  # первый запрос медленный — прогреваем

    def search_bm25(self, query, k=K_CANDIDATES):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [self.ids[i] for i in top]

    def search_dense(self, query, k=K_CANDIDATES):
        q = self.model.encode("query: " + query, normalize_embeddings=True)
        return self.col.query(query_embeddings=[q.tolist()], n_results=k, include=[])["ids"][0]


def fuse_rrf(r_bm25, r_dense, w_dense=0.5, rrf_k=60, k=K_CANDIDATES):
    """Взвешенный RRF: score = (1 - w)/(rrf_k + место в BM25) + w/(rrf_k + место в Dense).
    w = 0.5 — обычный RRF с равными весами (пропорционально), w = 1 — только Dense, w = 0 — только BM25."""
    scores = {}
    for weight, ranked in ((1 - w_dense, r_bm25), (w_dense, r_dense)):
        if weight == 0:
            continue
        for rank, cid in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0) + weight / (rrf_k + rank)
    return sorted(scores, key=scores.get, reverse=True)[:k]


def load_hybrid_config():
    """Параметры гибрида, подобранные 2_tune_hybrid.py на val. Если файла нет — равные веса."""
    if os.path.exists(HYBRID_CONFIG):
        with open(HYBRID_CONFIG, encoding="utf-8") as f:
            cfg = json.load(f)
        return cfg["w_dense"], cfg["rrf_k"]
    print(f"[!] {HYBRID_CONFIG} не найден — гибрид с равными весами. Сначала запустите 2_tune_hybrid.py")
    return 0.5, 60


# ---------- метрики ----------
def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def ndcg_at_k(ranked, relevant, k=10):
    rel = set(relevant)
    dcg = sum(1 / np.log2(i + 2) for i, c in enumerate(ranked[:k]) if c in rel)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal > 0 else 0.0


def mrr_at_k(ranked, relevant, k=10):
    for i, c in enumerate(ranked[:k], start=1):
        if c in relevant:
            return 1 / i
    return 0.0


def bootstrap_ci(values, n=1000, seed=42):
    """95% доверительный интервал среднего (бутстрэп). values — массив по вопросам."""
    values = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)
