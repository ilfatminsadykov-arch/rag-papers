"""Собирает вопросы, сгенерированные LLM, в файлы для обучения и оценки.

Вопросы сгенерированы LLM по аннотациям (промпты: data/questions_raw/PROMPT_*.md),
исходные ответы LLM лежат в data/questions_raw/*.json. Скрипт их только собирает и проверяет.

Выход:
  data/questions_test.json        — 300 подробных тестовых вопросов
  data/questions_test_short.json  — 300 коротких тестовых вопросов (ОСНОВНОЙ тест)
  data/questions_val_short.json   — 300 коротких вопросов val (подбор параметров)
  data/questions_train_short.json — 2400 коротких вопросов train (обучение реранкера)
  data/check_questions.csv        — 50 вопросов для ручной проверки (если файла ещё нет)

Запуск (из корня проекта): py src\\data\\make_questions.py   (уже выполнено, файлы есть)
"""
import glob
import json
import os
import random
import re

import pandas as pd
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[2])   # пути вида data/... считаются от корня проекта

SEED = 42
N_CHECK = 50
STOP = set("""a an the of in on for to and or with by from at as is are was were be been does do did how what
which who whom whose why when where can could would should may might will has have had this that these those
it its into than then there their them they between among about over under using use used based""".split())

chunks = pd.read_csv("data/chunks.csv", dtype={"chunk_id": str})
splits = pd.read_csv("data/splits.csv", dtype={"chunk_id": str})
text_by_id = dict(zip(chunks["chunk_id"], chunks["text"]))
source_by_id = dict(zip(chunks["chunk_id"], chunks["source"]))
test_ids = set(splits.loc[splits["split"] == "test", "chunk_id"])

# 1. Собираем все части
items = []
for path in sorted(glob.glob("data/questions_raw/test_part*_q.json")):
    with open(path, encoding="utf-8") as f:
        items += json.load(f)
print(f"Вопросов собрано: {len(items)}")

# Проверки: все вопросы относятся к тестовым статьям, без повторов
ids = [it["chunk_id"] for it in items]
assert set(ids) <= test_ids, "есть вопросы не по тестовым статьям"
assert len(ids) == len(set(ids)), "есть повторяющиеся статьи"


# 2. Совпадение слов вопроса с аннотацией (без служебных слов).
#    Если почти все слова вопроса есть в аннотации, BM25 получает «подсказку».
def content_words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


overlaps = []
for it in items:
    q = content_words(it["question"])
    d = content_words(text_by_id[it["chunk_id"]])
    it["overlap"] = round(len(q & d) / len(q), 3) if q else 0.0
    overlaps.append(it["overlap"])
print(f"Доля слов вопроса, которые есть в аннотации: среднее {sum(overlaps) / len(overlaps):.2f}, "
      f"медиана {sorted(overlaps)[len(overlaps) // 2]:.2f}")
print(f"Длина вопроса, слов: среднее {sum(len(it['question'].split()) for it in items) / len(items):.1f}")

# 3. Файл для оценки: вопрос + id правильной статьи
out = [{
    "question": it["question"],
    "relevant": [it["chunk_id"]],
    "source": source_by_id[it["chunk_id"]],
    "answer": it["answer"],
    "question_ru": it["question_ru"],
    "answer_ru": it["answer_ru"],
} for it in items]
with open("data/questions_test.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("Файл: data/questions_test.json")

# 4. 50 случайных вопросов для ручной проверки (по 25 из каждого источника)
random.seed(SEED)
check = []
for src in ("arxiv", "pubmed"):
    pool = [it for it in items if source_by_id[it["chunk_id"]] == src]
    check += random.sample(pool, N_CHECK // 2)
rows = [{
    "№": i + 1,
    "Вопрос (перевод)": it["question_ru"],
    "О чём статья (пересказ)": it["summary_ru"],
    "Эталонный ответ (перевод)": it["answer_ru"],
    "1. Ответ есть в статье? (да/нет)": "",
    "2. Вопрос конкретный? (да/нет)": "",
    "3. Не копирует название? (да/нет)": "",
    "Итог (ок/не ок)": "",
    "Комментарий": "",
    "Вопрос (англ.)": it["question"],
    "chunk_id": it["chunk_id"],
} for i, it in enumerate(check)]
# utf-8-sig и разделитель ";" — чтобы русский Excel открыл файл двойным щелчком без «кракозябр»
# Если файл уже есть (возможно, уже заполнен) — не перезаписываем.
if os.path.exists("data/check_questions.csv"):
    print("data/check_questions.csv уже есть — не перезаписываю")
else:
    pd.DataFrame(rows).to_csv("data/check_questions.csv", index=False, sep=";", encoding="utf-8-sig")
    print(f"Файл для ручной проверки: data/check_questions.csv ({len(rows)} вопросов)")

# 5. Второй набор — короткие вопросы (те же статьи, промпт data/questions_raw/PROMPT_questions_short.md)
short = []
for path in sorted(glob.glob("data/questions_raw/test_part*_short.json")):
    with open(path, encoding="utf-8") as f:
        short += json.load(f)
if short:
    assert {s["chunk_id"] for s in short} == set(ids), "короткие вопросы не по тем же статьям"
    ov = []
    for s in short:
        q = content_words(s["question_short"])
        d = content_words(text_by_id[s["chunk_id"]])
        ov.append(len(q & d) / len(q) if q else 0.0)
    print(f"\nКороткие вопросы: {len(short)}, длина в среднем "
          f"{sum(len(s['question_short'].split()) for s in short) / len(short):.1f} слов, "
          f"совпадение слов с аннотацией {sum(ov) / len(ov):.2f}")
    out_short = [{
        "question": s["question_short"],
        "relevant": [s["chunk_id"]],
        "source": source_by_id[s["chunk_id"]],
        "question_ru": s["question_short_ru"],
    } for s in short]
    with open("data/questions_test_short.json", "w", encoding="utf-8") as f:
        json.dump(out_short, f, ensure_ascii=False, indent=2)
    print("Файл: data/questions_test_short.json")


# 6. Короткие вопросы для val и train (тот же промпт, что у коротких тестовых)
for split in ("val", "train"):
    items = []
    for path in sorted(glob.glob(f"data/questions_raw/{split}_part*_short.json")):
        with open(path, encoding="utf-8") as f:
            items += json.load(f)
    expected = set(splits.loc[splits["split"] == split, "chunk_id"])
    ids = [it["chunk_id"] for it in items]
    assert len(ids) == len(set(ids)), f"{split}: повторяются статьи"
    assert set(ids) == expected, f"{split}: вопросы не совпадают со статьями выборки " \
                                 f"(нет {len(expected - set(ids))}, лишних {len(set(ids) - expected)})"
    out = [{"question": it["question_short"].strip(), "relevant": [it["chunk_id"]],
            "source": source_by_id[it["chunk_id"]]} for it in items]
    path = f"data/questions_{split}_short.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    n_words = sum(len(q["question"].split()) for q in out) / len(out)
    print(f"{split}: {len(out)} вопросов, в среднем {n_words:.1f} слов -> {path}")
