"""Этап 4в. Оценка ответов LLM на тестовых вопросах.

Вся система целиком (гибрид → реранкер → Qwen) отвечает на N случайных тестовых вопросов.
Автоматические метрики (считаются сразу):
  - context hit   — правильная статья попала в 4 статьи, которые получила LLM;
  - cites correct — ответ ссылается на правильную статью (её номер [n] есть в ответе);
  - refusal       — LLM ответила фразой отказа;
  - bad citation  — ссылка на несуществующий номер (например [7] при 4 статьях);
  - no citation   — ответ без единой ссылки (и не отказ).
Ручная проверка: файл reports/answers_check.csv, колонки заполняются вручную:
  correct  — 2 = ответ верный и по вопросу, 1 = частично, 0 = неверный или лишний отказ;
  grounded — 1 = все утверждения есть в процитированных статьях, 0 = есть выдуманное.
После заполнения: py src\\9_eval_answers.py --summary  — итог по ручной проверке.

Запуск: py src\\9_eval_answers.py            (30 вопросов, ~25–30 мин: LLM ~50 с на ответ)
        py src\\9_eval_answers.py --n 10     (быстрая проверка)
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import argparse
import json
import time

import numpy as np
import pandas as pd

from llm import DEFAULT_LLM, check_ollama, cited_numbers, generate, is_refusal
from reranker import load_app_reranker, rerank
from search import Retriever, fuse_rrf, load_hybrid_config, load_questions

OUT = "reports/answers_check.csv"
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=30, help="сколько тестовых вопросов")
p.add_argument("--llm", default=DEFAULT_LLM)
p.add_argument("--ctx", type=int, default=4, help="сколько статей отдать LLM")
p.add_argument("--summary", action="store_true", help="итог по заполненной ручной проверке")
args = p.parse_args()

if args.summary:
    df = pd.read_csv(OUT, encoding="utf-8-sig")
    done = df.dropna(subset=["correct", "grounded"])
    if done.empty:
        raise SystemExit(f"В {OUT} не заполнены колонки correct и grounded")
    print(f"Проверено вручную: {len(done)} из {len(df)}")
    print(f"  correctness: среднее {done['correct'].mean() / 2:.2f} (из 1); "
          f"верных полностью {(done['correct'] == 2).mean():.0%}, частично {(done['correct'] == 1).mean():.0%}, "
          f"неверных {(done['correct'] == 0).mean():.0%}")
    print(f"  groundedness: {done['grounded'].mean():.0%} ответов без выдуманных утверждений")
    raise SystemExit

check_ollama(args.llm)
r = Retriever()
w, k = load_hybrid_config()
with open("models/reranker_config.json", encoding="utf-8") as f:
    depth = json.load(f)["depth"]
reranker, rr_name = load_app_reranker(depth)
qs = load_questions("data/questions_test_short.json")
pick = np.random.default_rng(42).choice(len(qs), size=min(args.n, len(qs)), replace=False)
print(f"Вопросов: {len(pick)}, LLM {args.llm}, реранкер {rr_name}, статей в контексте: {args.ctx}")

generate("warm up", ["warm up text"], args.llm)   # первый запрос загружает модель в память — не считаем
rows = []
for n, qi in enumerate(pick, start=1):
    q = qs[qi]
    cid = q["relevant"][0]
    cand = fuse_rrf(r.search_bm25(q["question"]), r.search_dense(q["question"]), w, k)
    ranked, _ = rerank(reranker, q["question"], cand, r.text, depth)
    top = ranked[:args.ctx]
    answer, st = generate(q["question"], [r.text[c] for c in top], args.llm)
    cites = cited_numbers(answer)
    pos = top.index(cid) + 1 if cid in top else 0      # номер правильной статьи в контексте
    rows.append({"q_id": int(qi), "source": q["source"], "question": q["question"],
                 "correct_id": cid, "correct_pos": pos, "context_ids": " ".join(top),
                 "answer": answer, "context_hit": pos > 0, "cites_correct": pos in cites,
                 "refusal": is_refusal(answer), "bad_citation": any(c < 1 or c > len(top) for c in cites),
                 "no_citation": not cites and not is_refusal(answer), "llm_s": round(st["llm_s"], 1),
                 "correct": "", "grounded": ""})
    print(f"  {n}/{len(pick)}: {st['llm_s']:.0f} с | правильная статья в контексте: "
          f"{'#' + str(pos) if pos else 'нет'}, процитирована: {'да' if pos in cites else 'нет'}")

df = pd.DataFrame(rows)
os.makedirs("reports", exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8-sig")

hit = df[df["context_hit"]]
print(f"\n=== Автоматические метрики, {len(df)} вопросов ===")
print(f"  правильная статья в контексте LLM (context hit): {df['context_hit'].mean():.0%}")
print(f"  ответ ссылается на правильную статью:            {df['cites_correct'].mean():.0%} "
      f"(среди вопросов, где она в контексте: {hit['cites_correct'].mean():.0%})")
print(f"  отказов:                                         {df['refusal'].mean():.0%} "
      f"(из них при правильной статье в контексте: {hit['refusal'].sum()})")
print(f"  ссылок на несуществующий номер:                  {df['bad_citation'].sum()}")
print(f"  ответов без ссылок:                              {df['no_citation'].sum()}")
print(f"  время ответа LLM: медиана {df['llm_s'].median():.0f} с, максимум {df['llm_s'].max():.0f} с")
print(f"\nФайл: {OUT} — заполните колонки correct (0/1/2) и grounded (0/1), "
      f"затем: py src\\9_eval_answers.py --summary")
