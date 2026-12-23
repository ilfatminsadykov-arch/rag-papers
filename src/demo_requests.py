"""Отправляет сервису тестовые вопросы, чтобы на графиках Grafana появились данные.

Запуск (сервис уже работает): py src\\demo_requests.py             # 30 поисков + 2 ответа LLM
                              py src\\demo_requests.py --ask 0     # только поиск, быстро
"""
import argparse
import json
import random
import time
from pathlib import Path

import requests

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--search", type=int, default=30, help="сколько запросов /search")
p.add_argument("--ask", type=int, default=2, help="сколько запросов /ask (LLM, около минуты каждый)")
args = p.parse_args()

path = Path(__file__).resolve().parents[1] / "data" / "questions_test_short.json"
questions = [q["question"] for q in json.loads(path.read_text(encoding="utf-8"))]
random.seed(42)

for i, q in enumerate(random.sample(questions, args.search), start=1):
    r = requests.post(f"{args.url}/search", json={"query": q}, timeout=60)
    print(f"search {i}/{args.search}: {r.status_code}")
    time.sleep(1)

r = requests.post(f"{args.url}/search", json={"query": ""}, timeout=60)   # нарочно неверный запрос
print(f"пустой вопрос: {r.status_code} (ожидается 422)")

for i, q in enumerate(random.sample(questions, args.ask), start=1):
    r = requests.post(f"{args.url}/ask", json={"query": q}, timeout=900)
    data = r.json()
    print(f"ask {i}/{args.ask}: {r.status_code}", data.get("llm_error") or f"LLM {data['timings']['llm_s']} с")
