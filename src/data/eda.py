"""EDA — разведочный анализ корпуса для раздела «Данные» отчёта.

Строит графики в reports/figures/ и печатает таблицы со статистикой.
Запуск: py src\\data\\eda.py
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[2])   # пути вида data/... считаются от корня проекта
import json
import re

import matplotlib
matplotlib.use("Agg")                       # рисуем в файлы, окно не открываем
import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("reports/figures", exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 10})
COLORS = {"arxiv": "#4C72B0", "pubmed": "#DD8452"}
NAMES = {"arxiv": "arXiv (транспорт)", "pubmed": "PubMed Central (сон)"}

arx = pd.read_csv("data/papers_arxiv.csv", dtype={"doc_id": str})
pmc = pd.read_csv("data/papers_pubmed.csv", dtype={"doc_id": str})
papers = pd.concat([arx, pmc], ignore_index=True)
chunks = pd.read_csv("data/chunks.csv", dtype={"chunk_id": str})
papers["words"] = papers["abstract"].str.split().str.len()
chunks["tokens_approx"] = chunks["text"].apply(lambda t: len(re.findall(r"\w+", t)))

# 1. Общая статистика
print("=== Объём корпуса ===")
stat = papers.groupby("source").agg(
    статей=("doc_id", "count"),
    год_мин=("year", "min"), год_макс=("year", "max"),
    слов_в_аннотации_среднее=("words", "mean"),
    слов_медиана=("words", "median"),
    слов_мин=("words", "min"), слов_макс=("words", "max"),
).round(1)
print(stat.to_string())
stat.to_csv("reports/eda_summary.csv", encoding="utf-8")

print("\nПропуски:", papers[["title", "abstract", "year"]].isna().sum().to_dict())
print("Дубликаты doc_id:", int(papers["doc_id"].duplicated().sum()))
print("Дубликаты аннотаций:", int(papers["abstract"].duplicated().sum()))
long_share = (chunks["tokens_approx"] > 400).mean()
print(f"Фрагментов длиннее ~400 слов (могут обрезаться моделью на 512 токенах): {long_share:.1%}")

# 2. Статьи по годам
fig, ax = plt.subplots(figsize=(7, 3.5))
by_year = papers.groupby(["year", "source"]).size().unstack(fill_value=0)
by_year.rename(columns=NAMES).plot(kind="bar", ax=ax, color=[COLORS[c] for c in by_year.columns])
ax.set_xlabel("Год публикации"); ax.set_ylabel("Число статей"); ax.set_title("Статьи по годам")
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig("reports/figures/eda_years.png"); plt.close()

# 3. Длина аннотаций
fig, ax = plt.subplots(figsize=(7, 3.5))
for src, d in papers.groupby("source"):
    ax.hist(d["words"], bins=40, alpha=0.6, label=NAMES[src], color=COLORS[src])
ax.set_xlabel("Слов в аннотации"); ax.set_ylabel("Число статей"); ax.set_title("Длина аннотаций")
ax.legend(); plt.tight_layout(); plt.savefig("reports/figures/eda_length.png"); plt.close()

# 4. Категории arXiv и рубрики PubMed (топ-10)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (src, d) in zip(axes, papers.groupby("source")):
    top = d["category"].fillna("—").value_counts().head(10)[::-1]
    ax.barh(top.index, top.values, color=COLORS[src])
    ax.set_title(f"{NAMES[src]}: топ-10 категорий"); ax.set_xlabel("Число статей")
plt.tight_layout(); plt.savefig("reports/figures/eda_categories.png"); plt.close()

# 5. Лицензии PubMed
lic = pmc["license"].value_counts()
print("\n=== Лицензии PubMed ===\n" + lic.to_string())
fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(lic.index[::-1], lic.values[::-1], color=COLORS["pubmed"])
ax.set_title("PubMed Central: лицензии статей"); ax.set_xlabel("Число статей")
plt.tight_layout(); plt.savefig("reports/figures/eda_licenses.png"); plt.close()

# 6. Частые слова в аннотациях (без служебных) — показывает научную терминологию корпуса
STOP = set("""the of and in to a for with on is are we that this by as from be an was were our which
these at or can than its it has have been their also using based results not between study more
both two such into used use paper method methods proposed show shows however while each but all""".split())
for src, d in papers.groupby("source"):
    words = pd.Series([w for t in d["abstract"] for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in STOP])
    print(f"\nЧастые слова, {NAMES[src]}: " + ", ".join(words.value_counts().head(20).index))

# 7. Тестовые вопросы (если уже есть)
if os.path.exists("data/questions_test.json"):
    with open("data/questions_test.json", encoding="utf-8") as f:
        qs = pd.DataFrame(json.load(f))
    qs["words"] = qs["question"].str.split().str.len()
    print("\n=== Тестовые вопросы ===")
    print(qs.groupby("source")["words"].describe()[["count", "mean", "min", "max"]].round(1).to_string())

print("\nГрафики сохранены в reports/figures/")
