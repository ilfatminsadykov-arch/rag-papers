"""Тесты на настоящих моделях: ONNX-реранкер и весь поиск.
Пропускаются, если нет ONNX-модели или базы (например, на чужом компьютере). Идут ~30–60 с.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
from reranker import ONNX_INT8_PATH, FT_DIR, OnnxReranker  # noqa: E402

need_onnx = pytest.mark.skipif(not os.path.exists(ONNX_INT8_PATH), reason="нет ONNX-модели")
need_all = pytest.mark.skipif(not (os.path.exists(ONNX_INT8_PATH) and os.path.exists("index/chroma")),
                              reason="нет ONNX-модели или векторной базы")


@need_onnx
def test_onnx_reranker_prefers_relevant_text():
    rr = OnnxReranker(ONNX_INT8_PATH, FT_DIR)
    q = "how does shift work affect sleep quality"
    texts = ["Shift work and sleep. Night shift nurses reported poorer sleep quality and shorter sleep duration.",
             "Traffic signal control with reinforcement learning at urban intersections."]
    s = rr.score(q, texts)
    assert s.shape == (2,) and np.isfinite(s).all()
    assert s[0] > s[1]


@pytest.fixture(scope="module")
def pipeline():
    from rag import RAGPipeline
    return RAGPipeline()


@need_all
def test_pipeline_finds_relevant_articles(pipeline):
    """На 20 тестовых вопросах правильная статья должна быть в топ-10 почти всегда (на всём test — 94 %)."""
    with open("data/questions_test_short.json", encoding="utf-8") as f:
        qs = json.load(f)[:20]
    hits = 0
    for q in qs:
        res = pipeline.search(q["question"], top_k=10)
        hits += any(s["chunk_id"] in q["relevant"] for s in res["sources"])
    assert hits >= 16


@need_all
def test_pipeline_filters(pipeline):
    res = pipeline.search("sleep quality", top_k=10, year_from=2022, year_to=2023, source="pubmed")
    assert res["sources"]
    assert all(s["source"] == "pubmed" and 2022 <= s["year"] <= 2023 for s in res["sources"])
