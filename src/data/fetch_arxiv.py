"""Выгрузка статей arXiv по теме «транспорт» (2020–2025) со случайной выборкой.

Как работает:
  1. Для каждого года отдельно запрашиваем ВСЕ статьи по запросу (их около 4 700).
  2. Из всего списка берём случайные SAMPLE_SIZE статей с фиксированным SEED,
     поэтому при повторном запуске выборка будет та же (если arXiv не добавил статей).
  3. Сохраняем в data/papers_arxiv.csv.

Лицензия: используем только название и аннотацию. Метаданные arXiv (включая аннотации)
распространяются под CC0 1.0, поэтому их можно брать независимо от лицензии самой статьи.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[2])   # пути вида data/... считаются от корня проекта
import csv
import random
import re
from datetime import date

import arxiv

# Если на компьютере антивирус подменяет сертификаты, truststore берёт сертификаты
# из хранилища Windows. Тогда отключать проверку SSL не нужно.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

# 1. Параметры выборки. Их записываем в отчёт, чтобы выборку можно было повторить.
QUERY = "abs:traffic AND (cat:cs.RO OR cat:cs.LG)"
# Слово traffic встречается и в статьях про сетевой трафик. Их убираем по категориям:
# cs.NI — компьютерные сети, cs.CR — кибербезопасность.
EXCLUDE_CATS = {"cs.NI", "cs.CR"}
YEAR_FROM = 2020
YEAR_TO = 2025
SAMPLE_SIZE = 1500
SEED = 42
OUT_FILE = "data/papers_arxiv.csv"

os.makedirs("data", exist_ok=True)

# 2. Клиент. Пауза 3 секунды между запросами — так просит arXiv.
client = arxiv.Client(page_size=200, delay_seconds=3, num_retries=5)


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


# 3. Скачиваем статьи по годам (так запросы короче и реже обрываются)
papers = {}
n_excluded = 0
for year in range(YEAR_FROM, YEAR_TO + 1):
    search = arxiv.Search(
        query=f"{QUERY} AND submittedDate:[{year}01010000 TO {year}12312359]",
        max_results=None,  # все результаты
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Ascending,
    )
    n_before = len(papers)
    for r in client.results(search):
        if EXCLUDE_CATS & set(r.categories):
            n_excluded += 1
            continue
        doc_id = re.sub(r"v\d+$", "", r.get_short_id())  # 2005.11401 без v1, v2
        papers[doc_id] = {
            "doc_id": doc_id,
            "title": clean(r.title),
            "year": r.published.year,
            "category": r.primary_category,
            "abstract": clean(r.summary),
            "pdf_url": r.pdf_url,
            "source": "arxiv",
            "topic": "transport",
            "license": "CC0 (metadata)",
        }
    print(f"{year}: {len(papers) - n_before} статей")

all_papers = [p for p in papers.values() if p["abstract"]]
print(f"Исключено статей про сети и кибербезопасность: {n_excluded}")
print(f"Всего статей с аннотацией: {len(all_papers)}")

# 4. Случайная выборка с фиксированным зерном
random.seed(SEED)
sample = random.sample(all_papers, min(SAMPLE_SIZE, len(all_papers)))
sample.sort(key=lambda p: p["doc_id"])

# 5. Сохраняем
with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(sample[0].keys()))
    writer.writeheader()
    writer.writerows(sample)

print(f"В выборку взято: {len(sample)} (seed={SEED})")
print(f"Дата выгрузки: {date.today()}")
print(f"Файл: {OUT_FILE}")
