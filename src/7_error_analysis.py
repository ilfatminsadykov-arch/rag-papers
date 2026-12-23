"""Этап 4а. Анализ ошибок: где именно система ошибается на тесте и почему.

Для каждого из 300 тестовых вопросов записываем место правильной статьи на каждом шаге
(BM25, Dense, гибрид, после реранкера) и что система поставила на 1-е место вместо неё.
Ошибка = правильная статья не на 1-м месте после реранкера. Тип ошибки определяется автоматически:
  - "не найдена поиском"      — правильной статьи нет в первых 10 у гибрида, реранкер её не видит;
  - "реранкер опустил"        — у гибрида она стояла выше, реранкер сделал хуже;
  - "реранкер не поднял до 1" — была в десятке, реранкер поднял недостаточно.
Плюс тот же прогон для русских формулировок вопросов (question_ru): насколько хуже по-русски.

Реранкер — дообученный, PyTorch (как в итоговой таблице, nDCG@10 = 0,850).
Запуск: py src\\7_error_analysis.py      (~5–8 мин на CPU)
Результат: reports/test_rankings.csv — все 300 вопросов
           reports/errors.csv        — только ошибки (для ручного разбора, есть пустые колонки «категория»)
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import json
from collections import Counter

import numpy as np
import pandas as pd

from reranker import FT_DIR, TorchReranker
from search import Retriever, fuse_rrf, load_hybrid_config, load_questions, ndcg_at_k

with open("models/reranker_config.json", encoding="utf-8") as f:
    DEPTH = json.load(f)["depth"]
w, k = load_hybrid_config()
questions = load_questions("data/questions_test_short.json")
r = Retriever()
rr = TorchReranker(FT_DIR)
papers = pd.concat([pd.read_csv("data/papers_arxiv.csv", dtype={"doc_id": str}),
                    pd.read_csv("data/papers_pubmed.csv", dtype={"doc_id": str})])
title = dict(zip(papers["doc_id"], papers["title"]))


def place(ranked, cid):
    """Место статьи в списке (1, 2, ...), 0 — статьи в списке нет."""
    return ranked.index(cid) + 1 if cid in ranked else 0


def run(query):
    """Весь поиск для одного вопроса: списки BM25, Dense, гибрида и итоговый + оценки реранкера."""
    rb, rd = r.search_bm25(query), r.search_dense(query)
    rh = fuse_rrf(rb, rd, w, k)
    head = rh[:DEPTH]
    scores = rr.score(query, [r.text[c] for c in head])
    order = np.argsort(-scores, kind="stable")
    final = [head[i] for i in order] + rh[DEPTH:]
    score_of = {head[i]: float(scores[i]) for i in range(len(head))}
    return rb, rd, rh, final, score_of


rows = []
ndcg_ru = {"BM25": [], "Dense": [], "Hybrid": [], "Final": []}
for qi, q in enumerate(questions):
    cid = q["relevant"][0]
    rb, rd, rh, final, score_of = run(q["question"])
    p_h, p_f = place(rh, cid), place(final, cid)
    if p_f == 1:
        err = "ok"
    elif p_h == 0 or p_h > DEPTH:
        err = "не найдена поиском"
    elif p_f > p_h:
        err = "реранкер опустил"
    else:
        err = "реранкер не поднял до 1"
    row = {"q_id": qi, "source": q["source"], "question": q["question"], "question_ru": q.get("question_ru", ""),
           "correct_id": cid, "correct_title": title.get(cid, ""),
           "rank_bm25": place(rb, cid), "rank_dense": place(rd, cid), "rank_hybrid": p_h, "rank_final": p_f,
           "error_type": err, "score_correct": round(score_of.get(cid, float("nan")), 2)}
    for j in range(3):
        row[f"top{j + 1}_id"] = final[j]
        row[f"top{j + 1}_title"] = title.get(final[j], "")
        row[f"top{j + 1}_score"] = round(score_of.get(final[j], float("nan")), 2)
    # тот же вопрос по-русски
    if q.get("question_ru"):
        rb2, rd2, rh2, final2, _ = run(q["question_ru"])
        row["rank_final_ru"] = place(final2, cid)
        for name, lst in (("BM25", rb2), ("Dense", rd2), ("Hybrid", rh2), ("Final", final2)):
            ndcg_ru[name].append(ndcg_at_k(lst, [cid]))
    rows.append(row)
    if (qi + 1) % 50 == 0:
        print(f"  обработано вопросов: {qi + 1}/{len(questions)}")

df = pd.DataFrame(rows)
os.makedirs("reports", exist_ok=True)
df.to_csv("reports/test_rankings.csv", index=False, encoding="utf-8-sig")
errors = df[df["error_type"] != "ok"].copy()
errors["категория"] = ""
errors["комментарий"] = ""
errors.to_csv("reports/errors.csv", index=False, encoding="utf-8-sig")


# ---------- сводка ----------
def bucket(p):
    return "1" if p == 1 else "2–3" if 1 < p <= 3 else "4–10" if 3 < p <= 10 else "нет в 10"


n = len(df)
print(f"\n=== Место правильной статьи, {n} тестовых вопросов ===")
dist = pd.DataFrame({m: df[f"rank_{m}"].map(bucket).value_counts() for m in ("bm25", "dense", "hybrid", "final")})
print(dist.reindex(["1", "2–3", "4–10", "нет в 10"]).fillna(0).astype(int).to_string())

ok = df[(df["rank_hybrid"] > 0) & (df["rank_hybrid"] <= DEPTH)]
moves = Counter("поднял" if a < b else "опустил" if a > b else "без изменений"
                for a, b in zip(ok["rank_final"], ok["rank_hybrid"]))
print(f"\nРеранкер по сравнению с гибридом (вопросы, где статья была в первых {DEPTH}): {dict(moves)}")

print(f"\nОшибок (не на 1-м месте): {len(errors)} из {n} ({len(errors) / n:.0%})")
print(errors["error_type"].value_counts().to_string())
print("\nОшибки по источникам:")
print(errors.groupby("source").size().to_string())
same_src = (errors["top1_id"].map(r.chunks.set_index("chunk_id")["source"]) == errors["source"]).mean()
print(f"Статья на 1-м месте вместо правильной из того же источника: {same_src:.0%}")

if ndcg_ru["Final"]:
    print("\n=== Русские формулировки тех же вопросов, nDCG@10 ===")
    en = {"BM25": df["rank_bm25"], "Dense": df["rank_dense"], "Hybrid": df["rank_hybrid"], "Final": df["rank_final"]}
    for name in ndcg_ru:
        en_nd = np.mean([1 / np.log2(p + 1) if 0 < p <= 10 else 0 for p in en[name]])
        print(f"  {name:7s} англ. {en_nd:.3f}   рус. {np.mean(ndcg_ru[name]):.3f}")
    print(f"  На 1-м месте: англ. {(df['rank_final'] == 1).mean():.0%}, рус. {(df['rank_final_ru'] == 1).mean():.0%}")

print("\nФайлы: reports/test_rankings.csv, reports/errors.csv")
