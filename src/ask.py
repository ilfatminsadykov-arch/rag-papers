"""RAG целиком: вопрос → гибридный поиск → реранкер (ONNX) → ответ локальной LLM со ссылками на статьи.

LLM запускается через Ollama (бесплатно, локально): https://ollama.com
  1) установить Ollama;  2) в PowerShell: ollama pull qwen3.5:4b
  (если такой модели нет — ollama pull qwen3:4b и запускать с --llm qwen3:4b)

Запуск:
  py src\\ask.py "how does shift work affect sleep quality"        # один вопрос
  py src\\ask.py --bench 5                                          # замер скорости на 5 тестовых вопросах
Вопросы лучше задавать по-английски (статьи на английском; реранкер обучен на английском),
ответ LLM пишет по-русски.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import argparse
import json
import time

import numpy as np
import pandas as pd

from llm import DEFAULT_LLM, check_ollama, generate
from reranker import load_app_reranker, rerank
from search import Retriever, fuse_rrf, load_hybrid_config, load_questions

p = argparse.ArgumentParser()
p.add_argument("question", nargs="?", help="вопрос (по-английски)")
p.add_argument("--llm", default=DEFAULT_LLM, help="модель Ollama")
p.add_argument("--ctx", type=int, default=4, help="сколько статей отдать LLM")
p.add_argument("--bench", type=int, default=0, help="замер на N тестовых вопросах")
args = p.parse_args()
if not args.question and not args.bench:
    p.error("укажите вопрос в кавычках или --bench N")

check_ollama(args.llm)   # Ollama запущена и модель скачана

# --- поиск и реранкер ---
r = Retriever()
w, k = load_hybrid_config()
with open("models/reranker_config.json", encoding="utf-8") as f:
    depth = json.load(f)["depth"]
reranker, rr_name = load_app_reranker(depth)   # ONNX INT8, если есть
papers = pd.concat([pd.read_csv("data/papers_arxiv.csv", dtype={"doc_id": str}),
                    pd.read_csv("data/papers_pubmed.csv", dtype={"doc_id": str})]).set_index("doc_id")
meta = r.chunks.set_index("chunk_id")


def link(doc_id, source):
    return (f"https://arxiv.org/abs/{doc_id}" if source == "arxiv"
            else f"https://pmc.ncbi.nlm.nih.gov/articles/{doc_id}/")


def answer(question):
    t = {}
    t0 = time.perf_counter()
    cand = fuse_rrf(r.search_bm25(question), r.search_dense(question), w, k)
    t["поиск"] = time.perf_counter() - t0
    ranked, t["реранкер"] = rerank(reranker, question, cand, r.text, depth)
    top = ranked[:args.ctx]

    text, stats = generate(question, [r.text[c] for c in top], args.llm)
    t["LLM"] = stats.pop("llm_s")
    return text, top, t, stats


def show(question):
    text, top, t, st = answer(question)
    print(f"\nВопрос: {question}\n\nОтвет ({args.llm}):\n{text}\n\nИсточники:")
    for i, c in enumerate(top, start=1):
        m = meta.loc[c]
        title = papers.loc[m["doc_id"], "title"] if m["doc_id"] in papers.index else r.text[c].split(". ")[0]
        print(f"  [{i}] {title} ({m['year']}, {m['source']}) {link(m['doc_id'], m['source'])}")
    print(f"\nВремя: поиск {t['поиск'] * 1000:.0f} мс, реранкер {rr_name} {t['реранкер'] * 1000:.0f} мс, "
          f"LLM {t['LLM']:.1f} с | токенов: вход {st['prompt_tokens']}, выход {st['output_tokens']}, "
          f"чтение {st['prompt_tok_s']:.0f} ток/с, генерация {st['gen_tok_s']:.1f} ток/с")
    return t, st


if args.question:
    show(args.question)
else:
    qs = load_questions("data/questions_test_short.json")
    rng = np.random.default_rng(42)
    rows = []
    show("warm up: what is sleep")   # первый запрос загружает модель в память — его не считаем
    print("\n" + "=" * 80 + "\nЗАМЕР (первый запрос выше — прогрев, не учитывается)")
    for qi in rng.choice(len(qs), size=args.bench, replace=False):
        t, st = show(qs[qi]["question"])
        rows.append({"question": qs[qi]["question"], "search_ms": t["поиск"] * 1000,
                     "rerank_ms": t["реранкер"] * 1000, "llm_s": t["LLM"], **st})
    df = pd.DataFrame(rows)
    os.makedirs("reports", exist_ok=True)
    out = f"reports/llm_bench_{args.llm.replace(':', '_').replace('/', '_')}_ctx{args.ctx}.csv"
    df.round(2).to_csv(out, index=False)
    print("\n=== Итог замера ===")
    print(df[["search_ms", "rerank_ms", "llm_s", "prompt_tokens", "output_tokens", "prompt_tok_s", "gen_tok_s"]]
          .describe().loc[["mean", "50%", "max"]].round(1).to_string())
    print(f"Файл: {out}")
