"""Шаг 3. Экспорт дообученного реранкера в ONNX, оптимизация графа, квантование INT8 и замер скорости.

ONNX — универсальный формат модели; ONNX Runtime выполняет её без PyTorch (меньше зависимостей,
удобно для Docker). Варианты, которые сравниваем:
  ONNX FP32          — прямой экспорт: граф из сотен мелких операций (умножения, softmax, сложения…);
  ONNX FP32 опт.     — тот же граф после оптимизатора ONNX Runtime для моделей BERT: он склеивает
                       целые блоки (внимание, LayerNorm, GELU) в готовые быстрые операции;
  ONNX INT8 опт.     — оптимизированный граф с весами в 8 битах вместо 32: файл в ~4 раза меньше,
                       считается быстрее, ценой небольшой потери точности — её и проверяем.

Экспорт идёт «классическим» экспортёром (dynamo=False) и с eager-вниманием: только при таком графе
оптимизатор узнаёт блок внимания (проверено: при новом экспортёре склеиваются лишь LayerNorm и GELU).

Запуск: py src\\5_export_onnx.py      (~5 мин). Для честного замера скорости: ноутбук от сети,
        режим «Максимальная производительность», остальные программы закрыты.
Результат: models/reranker.onnx, models/reranker-opt.onnx, models/reranker-int8.onnx,
           reports/onnx_benchmark.csv
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # пути вида data/... считаются от корня проекта
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification

from reranker import FT_DIR, ONNX_INT8_PATH, ONNX_OPT_PATH, ONNX_PATH, OnnxReranker, TorchReranker, rerank
from search import ndcg_at_k

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
N_BENCH = 100   # вопросов val для сравнения точности и скорости
OPSET = 17
with open("models/reranker_config.json", encoding="utf-8") as f:
    DEPTH = json.load(f)["depth"]

tr = TorchReranker(FT_DIR)   # эталон для сравнения (обычная PyTorch-модель)


class Wrapper(torch.nn.Module):
    """Три входа BERT по именам, на выходе только logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).logits


# 1. Экспорт
names = ["input_ids", "attention_mask", "token_type_ids"]
sample = tr.encode("example query about sleep", ["first passage text " * 20, "second passage " * 30])
assert set(sample.keys()) == set(names), f"неожиданные входы токенизатора: {list(sample.keys())}"
model_eager = AutoModelForSequenceClassification.from_pretrained(FT_DIR, num_labels=1, attn_implementation="eager")
wrapper = Wrapper(model_eager).eval()
# Оси 0 (сколько пар) и 1 (длина в токенах) переменные: от запроса к запросу они разные
dyn = {n: {0: "batch", 1: "seq"} for n in names}
dyn["logits"] = {0: "batch"}
t0 = time.time()
torch.onnx.export(wrapper, tuple(sample[n] for n in names), ONNX_PATH, input_names=names,
                  output_names=["logits"], dynamic_axes=dyn, opset_version=OPSET, dynamo=False)
print(f"Opset {OPSET}; входы {names} формы [batch, seq] (обе оси переменные); выход logits [batch, 1]")
print(f"Экспорт: {ONNX_PATH} ({os.path.getsize(ONNX_PATH) / 2**20:.0f} МБ) за {time.time() - t0:.0f} с")

# 2. Оптимизация графа для BERT
from onnxruntime.transformers.optimizer import optimize_model

cfg = model_eager.config
opt = optimize_model(ONNX_PATH, model_type="bert", num_heads=cfg.num_attention_heads, hidden_size=cfg.hidden_size)
fused = {k: v for k, v in opt.get_fused_operator_statistics().items() if v}
opt.save_model_to_file(ONNX_OPT_PATH)
print(f"Оптимизация: {ONNX_OPT_PATH}, склеено блоков: {fused}")
if not fused.get("Attention") and not fused.get("MultiHeadAttention"):
    print("[!] Блок внимания НЕ склеился — ускорение будет меньше ожидаемого")

# 3. Квантование INT8 (динамическое: веса в int8, активации квантуются на лету)
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

# После склейки в графе есть операции из «домена» Microsoft, для которых квантователь не выводит тип
# сам — подсказываем, что по умолчанию тензоры float32
quantize_dynamic(ONNX_OPT_PATH, ONNX_INT8_PATH, weight_type=QuantType.QInt8,
                 extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT})
print(f"INT8: {ONNX_INT8_PATH} ({os.path.getsize(ONNX_INT8_PATH) / 2**20:.0f} МБ)")

# 4. Точность: совпадают ли оценки и итоговые места с PyTorch-моделью
with open("data/val_candidates.json", encoding="utf-8") as f:
    val = json.load(f)[:N_BENCH]
chunks = pd.read_csv("data/chunks.csv", dtype={"chunk_id": str})
text_by_id = dict(zip(chunks["chunk_id"], chunks["text"].astype(str)))
paths = {"PyTorch FP32": None, "ONNX FP32": ONNX_PATH, "ONNX FP32 опт.": ONNX_OPT_PATH, "ONNX INT8 опт.": ONNX_INT8_PATH}
models = {name: (tr if p is None else OnnxReranker(p)) for name, p in paths.items()}

ref = [tr.score(v["question"], [text_by_id[c] for c in v["candidates"][:DEPTH]]) for v in val[:20]]
for name in list(paths)[1:]:
    other = [models[name].score(v["question"], [text_by_id[c] for c in v["candidates"][:DEPTH]]) for v in val[:20]]
    diff = max(np.abs(a - b).max() for a, b in zip(ref, other))
    same_top1 = np.mean([np.argmax(a) == np.argmax(b) for a, b in zip(ref, other)])
    print(f"{name}: макс. расхождение оценок с PyTorch {diff:.4f}, тот же первый результат в {same_top1:.0%} вопросов")

# 5. Скорость реранкинга одного вопроса (DEPTH кандидатов) и nDCG@10 на N_BENCH вопросах val
rows = []
for name, m in models.items():
    for _ in range(3):
        rerank(m, "warm up", val[0]["candidates"], text_by_id, DEPTH)   # прогрев
    secs, nds = [], []
    for v in val:
        ranked, sec = rerank(m, v["question"], v["candidates"], text_by_id, DEPTH)
        secs.append(sec * 1000); nds.append(ndcg_at_k(ranked, v["relevant"]))
    p = paths[name]
    rows.append({"model": name, "val_ndcg@10": np.mean(nds),
                 "latency_p50_ms": np.median(secs), "latency_p95_ms": np.percentile(secs, 95),
                 "latency_p99_ms": np.percentile(secs, 99),
                 "size_mb": os.path.getsize(p) / 2**20 if p else
                 sum(os.path.getsize(os.path.join(FT_DIR, f)) for f in os.listdir(FT_DIR)) / 2**20})
res = pd.DataFrame(rows).set_index("model").round(3)
res["speedup"] = (res.loc["PyTorch FP32", "latency_p50_ms"] / res["latency_p50_ms"]).round(2)
pd.set_option("display.width", 200)
print(f"\n=== Реранкинг {DEPTH} кандидатов, {len(val)} вопросов val, CPU ({torch.get_num_threads()} потоков) ===")
print(res.to_string())
res.to_csv("reports/onnx_benchmark.csv")
print("Файл: reports/onnx_benchmark.csv")
