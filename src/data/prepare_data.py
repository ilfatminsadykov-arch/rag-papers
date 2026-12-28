"""Подготовка данных: статьи → фрагменты → разбиение на train / val / test.

Вход:  data/papers_arxiv.csv, data/papers_pubmed.csv   (скачаны fetch_arxiv.py и fetch_pubmed.py)
Выход: data/chunks.csv  — фрагменты «название. аннотация», одна статья = один фрагмент
       data/splits.csv  — какая статья в какой выборке

Разбиение ПО СТАТЬЯМ (одна статья не может попасть в две выборки — нет утечки), поровну по
источникам: на каждый источник 150 test + 150 val, остальные train. Итого 300 / 300 / 2400.

Запуск (из корня проекта): py src\\data\\prepare_data.py
"""
import csv
import os
from pathlib import Path

import pandas as pd

os.chdir(Path(__file__).resolve().parents[2])   # пути вида data/... считаются от корня проекта

FILES = ["data/papers_arxiv.csv", "data/papers_pubmed.csv"]
SEED = 42
N_TEST = 150   # на каждый источник
N_VAL = 150    # на каждый источник

# ---------- 1. Фрагменты ----------
papers = pd.concat([pd.read_csv(p, dtype={"doc_id": str}) for p in FILES], ignore_index=True)
papers = papers.drop_duplicates(subset="doc_id")
print("Статей по источникам:", papers["source"].value_counts().to_dict())

rows = []
for _, p in papers.iterrows():
    title = str(p["title"]).strip()
    abstract = str(p["abstract"]).strip() if pd.notna(p["abstract"]) else ""
    if not abstract:
        continue  # пустые аннотации не берём
    rows.append({"chunk_id": p["doc_id"],   # один фрагмент на статью, id совпадает с doc_id
                 "doc_id": p["doc_id"], "year": int(p["year"]), "source": p["source"],
                 "topic": p["topic"], "text": f"{title}. {abstract}"})
with open("data/chunks.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["chunk_id", "doc_id", "year", "source", "topic", "text"])
    writer.writeheader()
    writer.writerows(rows)
print(f"Фрагментов: {len(rows)} -> data/chunks.csv")

# ---------- 2. Разбиение train / val / test ----------
chunks = pd.read_csv("data/chunks.csv", dtype={"chunk_id": str, "doc_id": str})
parts = []
for source, group in chunks.groupby("source"):
    g = group.sample(frac=1, random_state=SEED).assign(split="train")   # перемешиваем с фиксированным seed
    g.iloc[:N_TEST, g.columns.get_loc("split")] = "test"
    g.iloc[N_TEST:N_TEST + N_VAL, g.columns.get_loc("split")] = "val"
    parts.append(g)
splits = pd.concat(parts)[["chunk_id", "doc_id", "source", "split"]].sort_values("chunk_id")
splits.to_csv("data/splits.csv", index=False, encoding="utf-8")

assert splits.groupby("doc_id")["split"].nunique().max() == 1   # проверка: нет статей в двух выборках
print(pd.crosstab(splits["source"], splits["split"], margins=True))
print("Файл: data/splits.csv")
