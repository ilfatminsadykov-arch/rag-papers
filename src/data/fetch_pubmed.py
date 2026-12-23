"""Выгрузка статей PubMed Central (Open Access) по теме «сон» (2020–2025) со случайной выборкой.

Как работает:
  1. Через E-utilities (esearch) получаем ВСЕ id статей по запросу. Запрос делаем по месяцам,
     потому что один запрос отдаёт не больше 10 000 id, а статей около 55 000.
  2. Перемешиваем id с фиксированным SEED.
  3. Скачиваем статьи пачками (efetch) и оставляем только научные статьи и обзоры
     с аннотацией и открытой лицензией, пока не наберём SAMPLE_SIZE.
  4. Сохраняем в data/papers_pubmed.csv в том же формате, что и arXiv.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[2])   # пути вида data/... считаются от корня проекта
import csv
import random
import re
import time
import xml.etree.ElementTree as ET
from datetime import date

import requests

# Если антивирус подменяет сертификаты, truststore берёт их из хранилища Windows.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

# 1. Параметры выборки (записываем в отчёт)
TERM = 'sleep[Title/Abstract] AND open access[filter]'
YEAR_FROM = 2020
YEAR_TO = 2025
SAMPLE_SIZE = 1500
SEED = 42
BATCH = 50                       # статей в одном запросе efetch
ARTICLE_TYPES = {"research-article", "review-article"}
OUT_FILE = "data/papers_pubmed.csv"

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
API_KEY = os.environ.get("NCBI_API_KEY")          # необязательно; с ключом можно чаще
PAUSE = 0.15 if API_KEY else 0.4                  # NCBI: не больше 3 запросов в секунду без ключа
COMMON = {"tool": "kurs_rag_student"}
if API_KEY:
    COMMON["api_key"] = API_KEY

os.makedirs("data", exist_ok=True)
session = requests.Session()


def get(endpoint, params, tries=5):
    """Запрос к E-utilities с паузой и повторами при сбоях сети."""
    for attempt in range(tries):
        try:
            time.sleep(PAUSE)
            r = session.post(BASE + endpoint, data={**COMMON, **params}, timeout=120)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            print(f"  ошибка ({e}), повтор через {5 * (attempt + 1)} с")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Не удалось выполнить запрос {endpoint}")


def text_of(el):
    """Весь текст элемента, включая вложенные теги, через пробел."""
    if el is None:
        return ""
    return re.sub(r"\s+", " ", " ".join(t.strip() for t in el.itertext())).strip()


def short_license(url_or_text):
    """https://creativecommons.org/licenses/by-nc/4.0/ -> CC BY-NC"""
    m = re.search(r"creativecommons\.org/(licenses|publicdomain)/([a-z\-]+)", url_or_text or "", re.I)
    if not m:
        return ""
    kind = m.group(2).lower()
    return "CC0" if kind in ("zero", "mark") else "CC " + kind.upper()


def parse_article(art):
    """Достаём нужные поля из XML одной статьи (формат JATS)."""
    meta = art.find("front/article-meta")
    if meta is None:
        return None

    pmcid = ""
    for aid in meta.findall("article-id"):
        if aid.get("pub-id-type") == "pmcid":
            pmcid = aid.text.strip()
    if not pmcid:
        pmcaid = meta.find("article-id[@pub-id-type='pmcaid']")
        pmcid = "PMC" + pmcaid.text.strip() if pmcaid is not None else ""

    # Год: самый ранний из дат публикации
    years = [int(y.text) for pd_ in meta.findall("pub-date") for y in pd_.findall("year")
             if y.text and y.text.strip().isdigit()]
    year = min(years) if years else None

    # Аннотация: первая обычная (не графическая и не краткая)
    abstract = ""
    for ab in meta.findall("abstract"):
        if ab.get("abstract-type") in (None, "", "structured", "summary"):
            abstract = text_of(ab)
            if abstract:
                break

    # Рубрика журнала (например, "Original Article"), иначе первая тема
    category = ""
    for sg in meta.findall("article-categories/subj-group"):
        if sg.get("subj-group-type") == "heading":
            category = text_of(sg.find("subject"))
            break
    if not category:
        category = text_of(meta.find("article-categories//subject"))

    # Лицензия: ссылка в <license>, <ali:license_ref> или в тексте лицензии
    lic = ""
    for el in meta.iter():
        if el.tag == "license" or el.tag.endswith("license_ref"):
            href = el.get("{http://www.w3.org/1999/xlink}href", "") or ""
            lic = short_license(href) or short_license(el.text) or short_license(text_of(el))
            if lic:
                break

    return {
        "doc_id": pmcid,
        "title": text_of(meta.find("title-group/article-title")),
        "year": year,
        "category": category,
        "abstract": abstract,
        "pdf_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        "source": "pubmed",
        "topic": "sleep",
        "license": lic,
        "_type": art.get("article-type", ""),
    }


# 2. Собираем все id по месяцам
all_ids = set()
for year in range(YEAR_FROM, YEAR_TO + 1):
    n_before = len(all_ids)
    for month in range(1, 13):
        last_day = 31 if month == 12 else (date(year, month + 1, 1) - date(year, month, 1)).days
        dates = f'"{year}/{month:02d}/01"[pdat] : "{year}/{month:02d}/{last_day}"[pdat]'
        r = get("esearch.fcgi", {"db": "pmc", "retmode": "json", "retmax": 10000,
                                 "term": f"({TERM}) AND ({dates})"})
        res = r.json()["esearchresult"]
        if int(res["count"]) > 10000:
            print(f"  ВНИМАНИЕ: {year}-{month:02d} больше 10 000 статей, часть потеряна")
        all_ids.update(res["idlist"])
    print(f"{year}: {len(all_ids) - n_before} id")
print(f"Всего id: {len(all_ids)}")

# 3. Перемешиваем с фиксированным зерном и скачиваем, пока не наберём выборку
ids = sorted(all_ids, key=int)
random.seed(SEED)
random.shuffle(ids)

rows, skipped = [], {"тип статьи": 0, "нет аннотации": 0, "нет лицензии CC": 0, "год": 0}
for start in range(0, len(ids), BATCH):
    if len(rows) >= SAMPLE_SIZE:
        break
    batch = ids[start:start + BATCH]
    r = get("efetch.fcgi", {"db": "pmc", "retmode": "xml", "id": ",".join(batch)})
    root = ET.fromstring(r.content)
    for art in root.iter("article"):
        p = parse_article(art)
        if p is None or p["_type"] not in ARTICLE_TYPES:
            skipped["тип статьи"] += 1
        elif not p["abstract"] or not p["title"]:
            skipped["нет аннотации"] += 1
        elif not p["license"]:
            skipped["нет лицензии CC"] += 1
        elif p["year"] is None or not (YEAR_FROM <= p["year"] <= YEAR_TO):
            skipped["год"] += 1
        elif len(rows) < SAMPLE_SIZE:
            del p["_type"]
            rows.append(p)
    print(f"  просмотрено {min(start + BATCH, len(ids))}, отобрано {len(rows)}")

rows.sort(key=lambda p: int(p["doc_id"][3:]))

# 4. Сохраняем
with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"\nВ выборку взято: {len(rows)} (seed={SEED})")
print("Пропущено:", skipped)
print("Лицензии:", {k: sum(r['license'] == k for r in rows) for k in sorted({r['license'] for r in rows})})
print(f"Дата выгрузки: {date.today()}")
print(f"Файл: {OUT_FILE}")
