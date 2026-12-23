"""Этап 4б. Интерпретация реранкера: на что модель смотрит, когда ставит оценку.

Метод — окклюзия (occlusion): убираем из текста по одному кусочку и смотрим, насколько упала оценка.
Чем сильнее упала — тем важнее этот кусочек для модели.
  1) Слова вопроса: убираем по одному слову из вопроса.
  2) Предложения статьи: убираем по одному предложению из «название. аннотация».
  3) Общая картина на 100 вопросах: важнее ли слова, которые буквально есть в статье,
     или модель учитывает и слова, которых в статье нет (смысл, а не совпадение).

Примеры берутся из reports/test_rankings.csv (сначала запустите 7_error_analysis.py):
удачные — реранкер поднял правильную статью на 1-е место, неудачные — ошибки реранкера.
Запуск: py src\\8_interpret.py      (~2–3 мин на CPU)
Результат: reports/interpret_words.csv, reports/interpret_sentences.csv, reports/interpret_global.csv,
           reports/figures/interpret_words.png
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import re

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reranker import FT_DIR, TorchReranker

N_EXAMPLES = 2      # удачных и неудачных примеров
N_GLOBAL = 100      # вопросов для общей картины

if not os.path.exists("reports/test_rankings.csv"):
    raise SystemExit("Нет reports/test_rankings.csv. Сначала запустите: py src\\7_error_analysis.py")
df = pd.read_csv("reports/test_rankings.csv", dtype={"correct_id": str, "top1_id": str})
chunks = pd.read_csv("data/chunks.csv", dtype={"chunk_id": str})
text = dict(zip(chunks["chunk_id"], chunks["text"].astype(str)))
rr = TorchReranker(FT_DIR)


def score(q, t):
    return float(rr.score(q, [t])[0])


def word_importance(question, doc):
    """Насколько падает оценка, если убрать из вопроса каждое слово."""
    words = question.split()
    base = score(question, doc)
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    drops = [base - float(rr.score(v, [doc])[0]) for v in variants]
    return words, drops, base


def sentence_importance(question, doc):
    """Насколько падает оценка, если убрать из статьи каждое предложение."""
    sents = re.split(r"(?<=[.!?])\s+", doc)
    base = score(question, doc)
    texts = [" ".join(sents[:i] + sents[i + 1:]) for i in range(len(sents))]
    drops = base - rr.score(question, texts)
    return sents, drops, base


# ---------- 1–2. Примеры ----------
good = df[(df["rank_final"] == 1) & (df["rank_hybrid"] > 1)].head(N_EXAMPLES)
bad = df[df["error_type"].isin(["реранкер не поднял до 1", "реранкер опустил"])].head(N_EXAMPLES)
examples = [("удачный", row) for _, row in good.iterrows()] + [("ошибка", row) for _, row in bad.iterrows()]

word_rows, sent_rows = [], []
for kind, row in examples:
    q = row["question"]
    targets = [("правильная", row["correct_id"])]
    if row["top1_id"] != row["correct_id"]:
        targets.append(("на 1-м месте вместо правильной", row["top1_id"]))
    print(f"\n[{kind}] {q}\n  гибрид: место {row['rank_hybrid']}, после реранкера: место {row['rank_final']}")
    for role, cid in targets:
        words, drops, base = word_importance(q, text[cid])
        print(f"  {role} статья ({cid}), оценка {base:.2f}: «{text[cid][:90]}…»")
        print("    вклад слов вопроса: " + ", ".join(f"{w} {d:+.2f}" for w, d in zip(words, drops)))
        for wd, d in zip(words, drops):
            word_rows.append({"q_id": row["q_id"], "kind": kind, "question": q, "article": role,
                              "article_id": cid, "word": wd, "drop": round(d, 3)})
        if role == "правильная":
            sents, sdrops, _ = sentence_importance(q, text[cid])
            top = np.argsort(-sdrops)[:3]
            for j in top:
                print(f"    важное предложение ({sdrops[j]:+.2f}): {sents[j][:110]}")
            for j, (s, d) in enumerate(zip(sents, sdrops)):
                sent_rows.append({"q_id": row["q_id"], "kind": kind, "question": q, "sentence_no": j,
                                  "drop": round(float(d), 3), "sentence": s})

os.makedirs("reports/figures", exist_ok=True)
pd.DataFrame(word_rows).to_csv("reports/interpret_words.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(sent_rows).to_csv("reports/interpret_sentences.csv", index=False, encoding="utf-8-sig")

# график: вклад слов вопроса для правильной статьи в каждом примере
fig, axes = plt.subplots(1, len(examples), figsize=(3.6 * len(examples), 3.2))
for ax, (kind, row) in zip(np.atleast_1d(axes), examples):
    d = [x for x in word_rows if x["q_id"] == row["q_id"] and x["article"] == "правильная"]
    ax.barh(range(len(d))[::-1], [x["drop"] for x in d],
            color=["#257de0" if x["drop"] > 0 else "#b5b5b5" for x in d])
    ax.set_yticks(range(len(d))[::-1], [x["word"] for x in d], fontsize=8)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_title(f"{kind}: место {row['rank_hybrid']} → {row['rank_final']}", fontsize=9, loc="left")
    ax.set_xlabel("падение оценки без слова", fontsize=8)
fig.tight_layout()
fig.savefig("reports/figures/interpret_words.png", dpi=150)
plt.close(fig)

# ---------- 3. Общая картина ----------
STOP = set("a an the of in on for to and or with by from at as is are how what which does do can".split())
glob = []
for _, row in df.head(N_GLOBAL).iterrows():
    doc = text[row["correct_id"]]
    doc_words = set(re.findall(r"\w+", doc.lower()))
    words, drops, _ = word_importance(row["question"], doc)
    for wd, d in zip(words, drops):
        key = re.sub(r"\W", "", wd.lower())
        if not key or key in STOP:
            continue
        glob.append({"word": wd, "drop": d, "in_article": key in doc_words})
g = pd.DataFrame(glob)
summary = g.groupby("in_article")["drop"].agg(["count", "mean", "median"]).round(3)
summary.index = summary.index.map({True: "слово есть в статье", False: "слова нет в статье"})
summary.to_csv("reports/interpret_global.csv", encoding="utf-8-sig")
print(f"\n=== Общая картина: {N_GLOBAL} вопросов, правильная статья, без служебных слов ===")
print(summary.to_string())
print("Положительное падение = слово помогает модели найти связь вопроса со статьёй.")
print("\nФайлы: reports/interpret_words.csv, reports/interpret_sentences.csv, reports/interpret_global.csv, "
      "reports/figures/interpret_words.png")
