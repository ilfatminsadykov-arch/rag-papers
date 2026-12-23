"""Шаг 2а. Обучающие примеры для реранкера: (вопрос, правильная статья, «трудные» неправильные).

Трудные отрицательные (hard negatives) — статьи, которые гибридный поиск ставит высоко, но они
не ответ на вопрос. Именно на них поиск ошибается, и именно их реранкер должен научиться отсеивать.
Случайная статья про сон для вопроса про транспорт — слишком лёгкий пример, ничему не учит.

Защита от утечки: отрицательные берутся только из train-статей (тексты val/test реранкер не видит).

Запуск: py src\\3_make_triplets.py      (~5 мин: поиск по 2400 вопросам)
Результат: data/rerank_train.jsonl  — {"query", "pos", "negs": [...]} по одному на вопрос
           data/val_candidates.json — кандидаты гибрида для val (для выбора лучшей эпохи при обучении)
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import json
import random
import time

import pandas as pd

from search import Retriever, fuse_rrf, load_hybrid_config, load_questions

N_NEG = 4          # отрицательных на вопрос
NEG_DEPTH = 30     # берём их из первых 30 результатов гибрида
TOP_RERANK = 30    # сколько кандидатов сохраняем для val
SEED = 42

random.seed(SEED)
splits = pd.read_csv("data/splits.csv", dtype={"chunk_id": str})
train_ids = set(splits.loc[splits["split"] == "train", "chunk_id"])
r = Retriever()
w, k = load_hybrid_config()
print(f"Гибрид: w_dense={w}, rrf_k={k}")


def hybrid(query):
    return fuse_rrf(r.search_bm25(query), r.search_dense(query), w, k)


# 1. Train: вопрос + правильная статья + 4 трудных отрицательных
train_q = load_questions("data/questions_train_short.json")
t0 = time.time()
pos_rank, n_written = [], 0
with open("data/rerank_train.jsonl", "w", encoding="utf-8") as f:
    for i, q in enumerate(train_q):
        pos = q["relevant"][0]
        ranked = hybrid(q["question"])
        pos_rank.append(ranked.index(pos) + 1 if pos in ranked else 0)
        pool = [c for c in ranked if c in train_ids and c != pos][:NEG_DEPTH]
        negs = random.sample(pool, min(N_NEG, len(pool)))
        f.write(json.dumps({"query": q["question"], "pos": r.text[pos],
                            "negs": [r.text[c] for c in negs], "pos_id": pos, "neg_ids": negs},
                           ensure_ascii=False) + "\n")
        n_written += 1
        if (i + 1) % 400 == 0:
            print(f"  train: {i + 1}/{len(train_q)}, {time.time() - t0:.0f} с")
found = [p for p in pos_rank if p]
print(f"Записано примеров: {n_written} -> data/rerank_train.jsonl")
print(f"Где гибрид ставит правильную статью на train: в топ-1 {sum(p == 1 for p in found) / len(pos_rank):.2f}, "
      f"в топ-10 {sum(p <= 10 for p in found) / len(pos_rank):.2f}, в топ-30 {sum(p <= 30 for p in found) / len(pos_rank):.2f}")

# 2. Val: кандидаты гибрида (первые 30) — на них при обучении проверяем реранкер после каждой эпохи
val_q = load_questions("data/questions_val_short.json")
val = [{"question": q["question"], "relevant": q["relevant"], "candidates": hybrid(q["question"])[:TOP_RERANK]}
       for q in val_q]
with open("data/val_candidates.json", "w", encoding="utf-8") as f:
    json.dump(val, f, ensure_ascii=False)
print(f"val: {len(val)} вопросов -> data/val_candidates.json")
