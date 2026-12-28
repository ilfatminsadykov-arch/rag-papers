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
        py src\\9_eval_answers.py --openai   (GPT на тех же вопросах и статьях, ~2 мин, ~1 цент, нужен ключ в .env)
        py src\\9_eval_answers.py --openai --summary   (итог ручной проверки GPT)
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import argparse
import json
import time

import numpy as np
import pandas as pd

from llm import (DEFAULT_LLM, OPENAI_MODEL, LLMError, check_ollama, cited_numbers, generate, generate_openai,
                 is_refusal)
from reranker import load_app_reranker, rerank
from search import Retriever, fuse_rrf, load_hybrid_config, load_questions

OUT = "reports/answers_check.csv"
OUT_OPENAI = "reports/answers_check_openai.csv"
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=30, help="сколько тестовых вопросов")
p.add_argument("--llm", default=DEFAULT_LLM)
p.add_argument("--ctx", type=int, default=4, help="сколько статей отдать LLM")
p.add_argument("--summary", action="store_true", help="итог по заполненной ручной проверке")
p.add_argument("--openai", action="store_true", help="ответы OpenAI на вопросы и статьи из answers_check.csv")
p.add_argument("--force", action="store_true", help="разрешить перезапись уже проверенного файла")
args = p.parse_args()
out_file = OUT_OPENAI if args.openai else OUT


def check_overwrite(path):
    """Не даёт случайно стереть ручную проверку."""
    if os.path.exists(path) and not args.force:
        old = pd.read_csv(path, encoding="utf-8-sig")
        if "correct" in old and old["correct"].notna().any():
            raise SystemExit(f"В {path} уже есть ручная проверка. Чтобы стереть её, добавьте --force")


def make_row(base, top, answer, llm_s):
    """Строка таблицы с автоматическими метриками. top — id статей в том порядке, как их видела LLM."""
    cites = cited_numbers(answer)
    pos = top.index(base["correct_id"]) + 1 if base["correct_id"] in top else 0   # номер правильной статьи
    return {**base, "correct_pos": pos, "context_ids": " ".join(top), "answer": answer, "context_hit": pos > 0,
            "cites_correct": pos in cites, "refusal": is_refusal(answer),
            "bad_citation": any(c < 1 or c > len(top) for c in cites),
            "no_citation": not cites and not is_refusal(answer), "llm_s": round(llm_s, 1),
            "correct": "", "grounded": ""}


def print_auto(df, name):
    hit = df[df["context_hit"]]
    print(f"\n=== Автоматические метрики, {name}, {len(df)} вопросов ===")
    print(f"  правильная статья в контексте LLM (context hit): {df['context_hit'].mean():.0%}")
    print(f"  ответ ссылается на правильную статью:            {df['cites_correct'].mean():.0%} "
          f"(среди вопросов, где она в контексте: {hit['cites_correct'].mean():.0%})")
    print(f"  отказов:                                         {df['refusal'].mean():.0%} "
          f"(из них при правильной статье в контексте: {hit['refusal'].sum()})")
    print(f"  ссылок на несуществующий номер:                  {df['bad_citation'].sum()}")
    print(f"  ответов без ссылок:                              {df['no_citation'].sum()}")
    print(f"  время ответа LLM: медиана {df['llm_s'].median():.1f} с, максимум {df['llm_s'].max():.1f} с")

if args.summary:
    df = pd.read_csv(out_file, encoding="utf-8-sig")
    done = df.dropna(subset=["correct", "grounded"])
    if done.empty:
        raise SystemExit(f"В {out_file} не заполнены колонки correct и grounded")
    print(f"Проверено вручную: {len(done)} из {len(df)}")
    print(f"  correctness: среднее {done['correct'].mean() / 2:.2f} (из 1); "
          f"верных полностью {(done['correct'] == 2).mean():.0%}, частично {(done['correct'] == 1).mean():.0%}, "
          f"неверных {(done['correct'] == 0).mean():.0%}")
    print(f"  groundedness: {done['grounded'].mean():.0%} ответов без выдуманных утверждений")
    raise SystemExit

check_overwrite(out_file)
if args.openai:
    if not os.path.exists(OUT):
        raise SystemExit(f"Нет {OUT}: сначала нужны ответы Qwen (py src\\9_eval_answers.py)")
    qwen = pd.read_csv(OUT, encoding="utf-8-sig", dtype={"correct_id": str, "context_ids": str}).head(args.n)
    chunks = pd.read_csv("data/chunks.csv", dtype={"chunk_id": str})
    text = dict(zip(chunks["chunk_id"], chunks["text"].astype(str)))
    print(f"Вопросов: {len(qwen)}, LLM {OPENAI_MODEL}, вопросы и статьи те же, что у Qwen")
    rows = []
    for n, q in enumerate(qwen.to_dict("records"), start=1):
        top = q["context_ids"].split()
        for attempt in (1, 2, 3):                     # сеть может моргнуть: до трёх попыток
            try:
                answer, st = generate_openai(q["question"], [text[c] for c in top])
                break
            except LLMError as e:
                print(f"  {n}/{len(qwen)}, попытка {attempt}: {e}")
                if attempt == 3:
                    raise SystemExit("Остановлено, файл не записан. Исправьте причину и запустите снова.")
                time.sleep(5)
        base = {c: q[c] for c in ("q_id", "source", "question", "correct_id")}
        rows.append({**make_row(base, top, answer, st["llm_s"]), "cost_usd": st["cost_usd"]})
        print(f"  {n}/{len(qwen)}: {st['llm_s']:.1f} с")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_OPENAI, index=False, encoding="utf-8-sig")
    print_auto(qwen, "Qwen")
    print_auto(df, OPENAI_MODEL)
    if df["cost_usd"].notna().all():
        print(f"  цена: всего {df['cost_usd'].sum() * 100:.2f} цента, в среднем {df['cost_usd'].mean() * 100:.3f} на ответ")
    print(f"\nФайл: {OUT_OPENAI}")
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
    base = {"q_id": int(qi), "source": q["source"], "question": q["question"], "correct_id": cid}
    rows.append(make_row(base, top, answer, st["llm_s"]))
    pos, cited = rows[-1]["correct_pos"], rows[-1]["cites_correct"]
    print(f"  {n}/{len(pick)}: {st['llm_s']:.0f} с | правильная статья в контексте: "
          f"{'#' + str(pos) if pos else 'нет'}, процитирована: {'да' if cited else 'нет'}")

df = pd.DataFrame(rows)
os.makedirs("reports", exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8-sig")

print_auto(df, args.llm)
print(f"\nФайл: {OUT} — заполните колонки correct (0/1/2) и grounded (0/1), "
      f"затем: py src\\9_eval_answers.py --summary")
