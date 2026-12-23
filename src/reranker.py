"""Реранкер (cross-encoder): общая часть для обучения, оценки, ONNX и приложения.

Cross-encoder читает вопрос и текст статьи ВМЕСТЕ и выдаёт одно число — насколько статья отвечает
на вопрос. Это точнее, чем сравнивать два отдельных вектора (как в Dense), но дороже: модель
прогоняется заново для каждой пары, поэтому переранжируем только первые N кандидатов гибрида.
"""
import time

import numpy as np

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"   # 22 млн параметров, обучен на MS MARCO (англ.)
FT_DIR = "models/reranker-ft"
ONNX_PATH = "models/reranker.onnx"              # прямой экспорт
ONNX_OPT_PATH = "models/reranker-opt.onnx"      # после оптимизатора ONNX Runtime (его использует приложение)
ONNX_INT8_PATH = "models/reranker-int8.onnx"    # оптимизированный + INT8
MAX_LEN = 256   # вопрос + начало аннотации в токенах; длиннее — обрезаем текст статьи


class TorchReranker:
    def __init__(self, path, max_len=MAX_LEN):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1)
        self.model.eval()
        self.max_len = max_len

    def encode(self, query, texts):
        return self.tok([query] * len(texts), list(texts), truncation="only_second",
                        max_length=self.max_len, padding=True, return_tensors="pt")

    def score(self, query, texts):
        with self.torch.inference_mode():
            return self.model(**self.encode(query, texts)).logits[:, 0].float().numpy()


class OnnxReranker:
    def __init__(self, onnx_path, tokenizer_path=FT_DIR, max_len=MAX_LEN, threads=None):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path)
        self.max_len = max_len

    def score(self, query, texts):
        enc = self.tok([query] * len(texts), list(texts), truncation="only_second",
                       max_length=self.max_len, padding=True, return_tensors="np")
        feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self.inputs}
        return self.sess.run(None, feed)[0][:, 0]


def rerank(reranker, query, candidates, text_by_id, depth):
    """Переставляет первые depth кандидатов по оценке реранкера, остальные оставляет как были.
    Возвращает (новый список, время реранкинга в секундах)."""
    head, tail = candidates[:depth], candidates[depth:]
    t0 = time.perf_counter()
    scores = reranker.score(query, [text_by_id[c] for c in head])
    sec = time.perf_counter() - t0
    order = np.argsort(-scores, kind="stable")
    return [head[i] for i in order] + tail, sec


def load_app_reranker(depth=10):
    """Реранкер для приложения: ONNX INT8 (в 2,5 раза быстрее, качество то же), иначе ONNX FP32, иначе PyTorch.
    Возвращает (реранкер, название)."""
    import os
    if os.path.exists(ONNX_INT8_PATH):
        rr, name = OnnxReranker(ONNX_INT8_PATH), "ONNX INT8"
    elif os.path.exists(ONNX_OPT_PATH):
        rr, name = OnnxReranker(ONNX_OPT_PATH), "ONNX FP32"
    else:
        rr, name = TorchReranker(FT_DIR), "PyTorch"
    rr.score("warm up", ["warm up text"] * depth)   # первый вызов медленный — прогреваем заранее
    return rr, name
