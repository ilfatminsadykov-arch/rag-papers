"""Шаг 2б. Дообучение реранкера (cross-encoder) на своих данных.

Исходная модель: cross-encoder/ms-marco-MiniLM-L6-v2 (обучена на запросах Bing, MS MARCO).
Дообучаем на 2400 train-вопросах: для каждого вопроса модель видит 1 правильную статью и
4 трудных неправильных (3_make_triplets.py) и учится ставить правильную выше.
Функция потерь — кросс-энтропия по группе из 5 статей (softmax по оценкам, правильная — класс 0).

После каждой эпохи проверяем на val (переранжируем первые 20 кандидатов гибрида) и сохраняем
лучшую эпоху. В конце на val выбираем глубину реранкинга (сколько кандидатов переставлять).
Test здесь не используется вообще.

Запуск:
  py src\\4_train_reranker.py --limit 40 --epochs 1     # пробный прогон за 2–3 мин: проверить, что всё работает
  py src\\4_train_reranker.py                           # полное обучение (на CPU ноутбука ~30–60 мин)
Результат: models/reranker-ft/ (модель), models/reranker_config.json, reports/reranker_train_log.csv
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import argparse
import json
import random
import time

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from reranker import BASE_MODEL, FT_DIR, MAX_LEN
from search import ndcg_at_k

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--batch", type=int, default=8, help="вопросов в шаге (каждый = 5 пар вопрос–статья)")
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--depth", type=int, default=20, help="сколько кандидатов val переранжировать при проверке")
p.add_argument("--limit", type=int, default=0, help="взять только N вопросов (для пробного запуска)")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True)
print(f"Потоков CPU: {torch.get_num_threads()}, GPU: {'есть' if torch.cuda.is_available() else 'нет'}")
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Данные
for need in ("data/rerank_train.jsonl", "data/val_candidates.json"):
    if not os.path.exists(need):
        raise SystemExit(f"Нет файла {need}. Сначала запустите: py src\\2_tune_hybrid.py, затем py src\\3_make_triplets.py")
with open("data/rerank_train.jsonl", encoding="utf-8") as f:
    train = [json.loads(line) for line in f]
with open("data/val_candidates.json", encoding="utf-8") as f:
    val = json.load(f)
if args.limit:
    train, val = train[:args.limit], val[:max(20, args.limit // 2)]
chunks = pd.read_csv("data/chunks.csv", dtype={"chunk_id": str})
text_by_id = dict(zip(chunks["chunk_id"], chunks["text"].astype(str)))
print(f"Обучающих вопросов: {len(train)}, вопросов val: {len(val)}")

# 2. Модель
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=1).to(device)


def score_pairs(queries, texts, bs=32):
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            enc = tok(queries[i:i + bs], texts[i:i + bs], truncation="only_second", max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            out.append(model(**enc).logits[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def val_scores(depth_max):
    """Оценки реранкера для первых depth_max кандидатов каждого вопроса val."""
    qs, ts = [], []
    for v in val:
        for c in v["candidates"][:depth_max]:
            qs.append(v["question"]); ts.append(text_by_id[c])
    s = score_pairs(qs, ts)
    res, pos = [], 0
    for v in val:
        n = len(v["candidates"][:depth_max])
        res.append(s[pos:pos + n]); pos += n
    return res


def val_ndcg(scores, depth):
    vals = []
    for v, s in zip(val, scores):
        head, tail = v["candidates"][:depth], v["candidates"][depth:]
        order = np.argsort(-s[:depth], kind="stable")
        vals.append(ndcg_at_k([head[i] for i in order] + tail, v["relevant"]))
    return float(np.mean(vals))


hyb = float(np.mean([ndcg_at_k(v["candidates"], v["relevant"]) for v in val]))
t0 = time.time()
base = val_ndcg(val_scores(args.depth), args.depth)
print(f"val nDCG@10: гибрид без реранкера {hyb:.3f}; исходный реранкер (без дообучения) {base:.3f} "
      f"[проверка заняла {time.time() - t0:.0f} с]")
log = [{"epoch": 0, "train_loss": None, "val_ndcg@10": base, "minutes": 0}]

# 3. Обучение
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps_per_epoch = (len(train) + args.batch - 1) // args.batch
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs)
best = base
model.save_pretrained(FT_DIR); tok.save_pretrained(FT_DIR)   # на случай, если дообучение не поможет
t_start = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    random.shuffle(train)
    losses, t_ep = [], time.time()
    for step in range(steps_per_epoch):
        batch = train[step * args.batch:(step + 1) * args.batch]
        group = 1 + max(len(ex["negs"]) for ex in batch)
        batch = [ex for ex in batch if len(ex["negs"]) == group - 1]   # группы одного размера
        qs = [ex["query"] for ex in batch for _ in range(group)]
        ts = [t for ex in batch for t in [ex["pos"]] + ex["negs"]]
        enc = tok(qs, ts, truncation="only_second", max_length=MAX_LEN, padding=True,
                  return_tensors="pt").to(device)
        logits = model(**enc).logits[:, 0].view(len(batch), group)
        loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        losses.append(loss.item())
        if (step + 1) % 25 == 0 or step + 1 == steps_per_epoch:
            el = time.time() - t_ep
            print(f"  эпоха {epoch}, шаг {step + 1}/{steps_per_epoch}, loss {np.mean(losses[-25:]):.3f}, "
                  f"осталось в эпохе ~{el / (step + 1) * (steps_per_epoch - step - 1) / 60:.0f} мин")
    nd = val_ndcg(val_scores(args.depth), args.depth)
    minutes = (time.time() - t_start) / 60
    print(f"Эпоха {epoch}: train loss {np.mean(losses):.3f}, val nDCG@10 {nd:.3f}, прошло {minutes:.0f} мин")
    log.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_ndcg@10": nd, "minutes": minutes})
    if nd > best:
        best = nd
        model.save_pretrained(FT_DIR); tok.save_pretrained(FT_DIR)
        print(f"  -> лучшая эпоха, сохранено в {FT_DIR}")
pd.DataFrame(log).round(4).to_csv("reports/reranker_train_log.csv", index=False)

# 4. Глубина реранкинга: сколько кандидатов гибрида переставлять (выбор на val, лучшей моделью)
model = AutoModelForSequenceClassification.from_pretrained(FT_DIR, num_labels=1).to(device)
scores = val_scores(30)
depths = {d: val_ndcg(scores, d) for d in (10, 20, 30)}
print("val nDCG@10 по глубине реранкинга: " + ", ".join(f"{d}: {v:.3f}" for d, v in depths.items()))
# берём наименьшую глубину, которая не хуже лучшей больше чем на 0.005 — она быстрее
top = max(depths.values())
depth = min(d for d, v in depths.items() if v >= top - 0.005)
with open("models/reranker_config.json", "w", encoding="utf-8") as f:
    json.dump({"base_model": BASE_MODEL, "depth": depth, "max_len": MAX_LEN,
               "val_ndcg@10_hybrid": round(hyb, 4), "val_ndcg@10_base_reranker": round(base, 4),
               "val_ndcg@10_finetuned": round(best, 4), "epochs": args.epochs, "lr": args.lr,
               "train_questions": len(train)}, f, indent=2)
print(f"Глубина реранкинга: {depth}. Итог на val: гибрид {hyb:.3f} -> исходный реранкер {base:.3f} -> "
      f"дообученный {best:.3f}")
print("Файлы: models/reranker-ft/, models/reranker_config.json, reports/reranker_train_log.csv")
