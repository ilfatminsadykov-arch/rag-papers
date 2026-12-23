"""Шаг 1. Подбор параметров гибрида на val и проверка на test.

Гибрид = взвешенный RRF: score = (1 - w)/(k + место в BM25) + w/(k + место в Dense).
  w — вес векторного поиска (0 — только BM25, 1 — только Dense, 0.5 — обычный RRF);
  k — константа RRF (чем меньше, тем сильнее решают первые места списков).
Параметры выбираем ТОЛЬКО по val (300 коротких вопросов), чтобы test остался честным.
Затем один раз считаем test: равные веса (как раньше) против подобранных.

Запуск: py src\\2_tune_hybrid.py        (~3–4 мин)
Результат: models/hybrid_config.json (его читают следующие скрипты),
           reports/hybrid_grid_val.csv, reports/hybrid_test.csv
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import json
import time

import numpy as np
import pandas as pd

from search import (HYBRID_CONFIG, Retriever, bootstrap_ci, fuse_rrf, load_questions, ndcg_at_k,
                       recall_at_k)

W_GRID = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
K_GRID = [10, 30, 60, 100]

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
r = Retriever()


def run_lists(questions):
    """Списки BM25 и Dense считаем один раз; перебор весов потом мгновенный."""
    out = []
    for q in questions:
        out.append((r.search_bm25(q["question"]), r.search_dense(q["question"]), q["relevant"]))
    return out


def score(lists, w, k):
    return np.array([ndcg_at_k(fuse_rrf(b, d, w, k), rel) for b, d, rel in lists])


# 1. Перебор на val
t0 = time.time()
val = run_lists(load_questions("data/questions_val_short.json"))
print(f"val: {len(val)} вопросов, поиск {time.time() - t0:.0f} с")
grid = [{"w_dense": w, "rrf_k": k, "ndcg@10": score(val, w, k).mean()} for k in K_GRID for w in W_GRID]
grid = pd.DataFrame(grid)
grid.round(4).to_csv("reports/hybrid_grid_val.csv", index=False)
print("\nnDCG@10 на val (строки — вес Dense w, столбцы — константа k):")
print(grid.pivot(index="w_dense", columns="rrf_k", values="ndcg@10").round(3).to_string())

best = grid.loc[grid["ndcg@10"].idxmax()]
w_best, k_best = float(best["w_dense"]), int(best["rrf_k"])
print(f"\nЛучшее на val: w = {w_best}, k = {k_best}, nDCG@10 = {best['ndcg@10']:.3f} "
      f"(равные веса w=0.5, k=60: {grid.query('w_dense == 0.5 and rrf_k == 60')['ndcg@10'].iloc[0]:.3f})")
with open(HYBRID_CONFIG, "w", encoding="utf-8") as f:
    json.dump({"w_dense": w_best, "rrf_k": k_best, "val_ndcg@10": round(float(best["ndcg@10"]), 4),
               "chosen_on": "data/questions_val_short.json"}, f, indent=2)
print(f"Сохранено: {HYBRID_CONFIG}")

# 2. Один прогон на test
test = run_lists(load_questions("data/questions_test_short.json"))
variants = {
    "BM25": (0.0, 60),
    "Dense": (1.0, 60),
    "Hybrid (w=0.5, k=60)": (0.5, 60),
    f"Hybrid (w={w_best}, k={k_best})": (w_best, k_best),
}
rows, per_q = [], {}
for name, (w, k) in variants.items():
    ranked = [fuse_rrf(b, d, w, k) for b, d, _ in test]
    nd = np.array([ndcg_at_k(rk, rel) for rk, (_, _, rel) in zip(ranked, test)])
    per_q[name] = nd
    lo, hi = bootstrap_ci(nd)
    rows.append({"method": name,
                 "recall@10": np.mean([recall_at_k(rk, rel, 10) for rk, (_, _, rel) in zip(ranked, test)]),
                 "recall@20": np.mean([recall_at_k(rk, rel, 20) for rk, (_, _, rel) in zip(ranked, test)]),
                 "ndcg@10": nd.mean(), "ci_low": lo, "ci_high": hi})
res = pd.DataFrame(rows).set_index("method").round(3)
print(f"\n=== test, {len(test)} коротких вопросов ===")
print(res.to_string())
res.to_csv("reports/hybrid_test.csv")

tuned = f"Hybrid (w={w_best}, k={k_best})"
for other in ("Dense", "Hybrid (w=0.5, k=60)"):
    if other == tuned:
        continue
    diff = per_q[tuned] - per_q[other]
    lo, hi = bootstrap_ci(diff)
    verdict = "значима" if lo > 0 or hi < 0 else "НЕ значима (интервал содержит 0)"
    print(f"разница {tuned} − {other}: {diff.mean():+.3f} [{lo:+.3f}; {hi:+.3f}] — {verdict}")
