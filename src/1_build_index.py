"""Строит векторную базу (ChromaDB) по фрагментам.

Что делает:
  1. Считает эмбеддинг (вектор из 384 чисел) для каждого фрагмента моделью e5.
  2. Сохраняет векторы, тексты и метаданные (год, источник, тема) в папку index/chroma.
Запускать заново нужно только после изменения фрагментов или модели.

Запуск: py src\\1_build_index.py
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import argparse
import time

# Если антивирус подменяет сертификаты, truststore берёт их из хранилища Windows
# (нужно, чтобы модель скачалась с HuggingFace без SSL-ошибок).
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"
DB_PATH = "index/chroma"
BATCH = 64

parser = argparse.ArgumentParser()
parser.add_argument("--chunks", default="data/chunks.csv", help="CSV с фрагментами")
parser.add_argument("--collection", default="chunks", help="имя коллекции в базе")
args = parser.parse_args()

# 1. Фрагменты
chunks = pd.read_csv(args.chunks, dtype={"chunk_id": str, "doc_id": str})
print(f"Фрагментов: {len(chunks)} (файл {args.chunks}, коллекция {args.collection})")

# 2. Модель. Первый запуск скачает её (~470 МБ) в кэш HuggingFace.
model = SentenceTransformer(MODEL_NAME, device="cpu")
model.max_seq_length = 512

# 3. Эмбеддинги. Модели e5 требуют приставку "passage: " у документов и "query: " у вопросов.
t0 = time.time()
emb = model.encode(
    ["passage: " + str(t) for t in chunks["text"]],
    batch_size=BATCH,
    normalize_embeddings=True,   # длина вектора 1, тогда косинус = скалярное произведение
    show_progress_bar=True,
)
print(f"Эмбеддинги посчитаны за {time.time() - t0:.0f} с, размер {emb.shape}")

# 4. Создаём коллекцию заново (старую удаляем, чтобы не было дублей)
client = chromadb.PersistentClient(path=DB_PATH)
if args.collection in [c.name for c in client.list_collections()]:
    client.delete_collection(args.collection)
col = client.create_collection(
    name=args.collection,
    configuration={"hnsw": {"space": "cosine"}},  # индекс HNSW, мера — косинусное расстояние
    metadata={"model": MODEL_NAME},
)

# 5. Записываем пачками (у Chroma есть ограничение на размер одной пачки)
step = 1000
for i in range(0, len(chunks), step):
    part = chunks.iloc[i:i + step]
    col.add(
        ids=part["chunk_id"].tolist(),
        embeddings=emb[i:i + step].tolist(),
        documents=part["text"].astype(str).tolist(),
        metadatas=[
            {"doc_id": r.doc_id, "year": int(r.year), "source": r.source, "topic": r.topic}
            for r in part.itertuples()
        ],
    )

print(f"В базе записей: {col.count()}")
print(f"База сохранена в папку {DB_PATH}, коллекция {args.collection}")
