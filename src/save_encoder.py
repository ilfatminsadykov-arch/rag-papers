"""Сохраняет энкодер e5 в models/e5, чтобы он попал внутрь Docker-образа.

Запустить один раз перед сборкой образа: py src\\save_encoder.py
Модель берётся из кэша HuggingFace; если её там нет — скачивается (~470 МБ).
При сборке Docker скрипт запускается сам и ничего не делает, если папка уже есть.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])

from search import E5_LOCAL, E5_MODEL

if os.path.exists(f"{E5_LOCAL}/modules.json"):
    print(f"{E5_LOCAL} уже есть")
else:
    from sentence_transformers import SentenceTransformer
    SentenceTransformer(E5_MODEL, device="cpu").save(E5_LOCAL)
    print(f"Сохранено: {E5_LOCAL}")
