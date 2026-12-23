"""Итоговое сравнение на test (300 коротких вопросов): все методы поиска с реранкером и без.

Методы:
  BM25, Dense                           — как раньше
  Hybrid                                — гибрид с весом, подобранным на val (2_tune_hybrid.py)
  Hybrid + реранкер (исходный)          — ms-marco-MiniLM без дообучения
  Hybrid + реранкер (дообученный)       — PyTorch
  Hybrid + реранкер (ONNX FP32 / INT8)  — та же модель в ONNX Runtime, оптимизированный граф (5_export_onnx.py)
Задержка = полное время ответа на вопрос: BM25 + Dense + объединение + реранкинг.

Все параметры (вес гибрида, глубина реранкинга, эпоха) выбраны на val — test используется только здесь.

Запуск: py src\\6_evaluate.py      (~10–15 мин на CPU) — основной тест, короткие вопросы
        py src\\6_evaluate.py --questions data/questions_test.json --name long   — подробные вопросы
Результат: reports/<name>_summary.csv, <name>_ci.csv, <name>_per_question.csv (name по умолчанию final)
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import argparse
import json
import time

import numpy as np
import pandas as pd

from reranker import BASE_MODEL, FT_DIR, ONNX_INT8_PATH, ONNX_OPT_PATH, OnnxReranker, TorchReranker, rerank
from search import (Retriever, bootstrap_ci, fuse_rrf, load_hybrid_config, load_questions, mrr_at_k,
                       ndcg_at_k, recall_at_k)

with open("models/reranker_config.json", encoding="utf-8") as f:
    DEPTH = json.load(f)["depth"]
w, k = load_hybrid_config()
ap = argparse.ArgumentParser()
ap.add_argument("--questions", default="data/questions_test_short.json")
ap.add_argument("--name", default="final", help="приставка файлов с результатами")
args = ap.parse_args()
questions = load_questions(args.questions)
r = Retriever()
print(f"Вопросов: {len(questions)}; гибрид w_dense={w}, rrf_k={k}; реранкинг первых {DEPTH} кандидатов")

rerankers = {"+ реранкер исходный": TorchReranker(BASE_MODEL),
             "+ реранкер дообуч. (PyTorch)": TorchReranker(FT_DIR)}
if os.path.exists(ONNX_OPT_PATH):
    rerankers["+ реранкер дообуч. (ONNX FP32)"] = OnnxReranker(ONNX_OPT_PATH)
if os.path.exists(ONNX_INT8_PATH):
    rerankers["+ реранкер дообуч. (ONNX INT8)"] = OnnxReranker(ONNX_INT8_PATH)
for m in rerankers.values():            # прогрев
    m.score("warm up", ["text"] * DEPTH)

rows = []
for qi, q in enumerate(questions):
    t0 = time.perf_counter(); rb = r.search_bm25(q["question"]); tb = time.perf_counter() - t0
    t0 = time.perf_counter(); rd = r.search_dense(q["question"]); td = time.perf_counter() - t0
    t0 = time.perf_counter(); rh = fuse_rrf(rb, rd, w, k); th = tb + td + time.perf_counter() - t0
    results = {"BM25": (rb, tb), "Dense": (rd, td), "Hybrid": (rh, th)}
    for name, m in rerankers.items():
        ranked, sec = rerank(m, q["question"], rh, r.text, DEPTH)
        results["Hybrid " + name] = (ranked, th + sec)
    for name, (ranked, sec) in results.items():
        rel = q["relevant"]
        rows.append({"q_id": qi, "source": q["source"], "method": name, "latency_ms": sec * 1000,
                     "recall@5": recall_at_k(ranked, rel, 5), "recall@10": recall_at_k(ranked, rel, 10),
                     "recall@20": recall_at_k(ranked, rel, 20), "mrr@10": mrr_at_k(ranked, rel),
                     "ndcg@10": ndcg_at_k(ranked, rel)})
    if (qi + 1) % 50 == 0:
        print(f"  обработано вопросов: {qi + 1}")

df = pd.DataFrame(rows)
df.to_csv(f"reports/{args.name}_per_question.csv", index=False)
metrics = ["recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10"]
g = df.groupby("method", sort=False)
summ = g[metrics].mean()
summ["p50_ms"] = g["latency_ms"].median()
summ["p95_ms"] = g["latency_ms"].quantile(0.95)
summ["p99_ms"] = g["latency_ms"].quantile(0.99)
summ = summ.round(3)
pd.set_option("display.width", 200)
print(f"\n=== Итог: {args.questions}, {len(questions)} вопросов ===")
print(summ.to_string())
summ.to_csv(f"reports/{args.name}_summary.csv")

print("\nnDCG@10 по источникам:")
print(df.pivot_table(index="method", columns="source", values="ndcg@10", sort=False).round(3).to_string())

# Доверительные интервалы и значимость разниц
nd = df.pivot(index="q_id", columns="method", values="ndcg@10")
ci_rows = []
print("\nnDCG@10 с 95% доверительным интервалом:")
for m in nd.columns:
    lo, hi = bootstrap_ci(nd[m])
    print(f"  {m:40s} {nd[m].mean():.3f} [{lo:.3f}; {hi:.3f}]")
    ci_rows.append({"what": m, "mean": nd[m].mean(), "ci_low": lo, "ci_high": hi})
pairs = [("Hybrid + реранкер дообуч. (PyTorch)", "Hybrid"),
         ("Hybrid + реранкер дообуч. (PyTorch)", "Hybrid + реранкер исходный"),
         ("Hybrid + реранкер исходный", "Hybrid"),
         ("Hybrid + реранкер дообуч. (PyTorch)", "Dense"),
         ("Hybrid + реранкер дообуч. (ONNX INT8)", "Hybrid + реранкер дообуч. (PyTorch)")]
print("\nРазница nDCG@10 (значима, если интервал не содержит 0):")
for a, b in pairs:
    if a in nd and b in nd:
        diff = nd[a] - nd[b]
        lo, hi = bootstrap_ci(diff)
        verdict = "значима" if lo > 0 or hi < 0 else "НЕ значима"
        print(f"  {a} − {b}: {diff.mean():+.3f} [{lo:+.3f}; {hi:+.3f}] — {verdict}")
        ci_rows.append({"what": f"{a} − {b}", "mean": diff.mean(), "ci_low": lo, "ci_high": hi})
pd.DataFrame(ci_rows).round(4).to_csv(f"reports/{args.name}_ci.csv", index=False)
print(f"\nФайлы: reports/{args.name}_summary.csv, reports/{args.name}_ci.csv, reports/{args.name}_per_question.csv")
