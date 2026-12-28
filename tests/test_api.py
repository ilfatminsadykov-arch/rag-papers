"""Тесты API на заглушке пайплайна: проверяют валидацию, форму ответа и обработку ошибок.
Модели не загружаются, поэтому тесты идут ~1 с.

Запуск: py -m pytest tests -v
"""
import pytest
from fastapi.testclient import TestClient

from api import create_app

INFO = {"reranker": "ONNX INT8", "reranker_file": "reranker-int8.onnx", "reranker_sha256": "abc123def456",
        "reranker_size_mb": 21.8, "rerank_depth": 10, "encoder": "intfloat/multilingual-e5-small",
        "hybrid": {"w_dense": 0.5, "rrf_k": 10}, "n_documents": 3000}


class FakePipeline:
    """Ведёт себя как RAGPipeline, но без моделей. Запоминает последний вызов."""
    model_info = INFO
    llm_model = "qwen3.5:4b"

    def __init__(self, llm_ok=True):
        self.llm_ok = llm_ok
        self.last_call = None

    def info(self):
        return {**INFO, "llm_model": self.llm_model, "llm_available": self.llm_ok,
                "openai_model": "gpt-6-luna", "openai_available": True}

    def search(self, query, top_k=5, year_from=None, year_to=None, source="all"):
        self.last_call = (query, top_k, year_from, year_to, source)
        src = [{"n": i, "chunk_id": f"id{i}", "doc_id": f"id{i}", "title": f"Paper {i}", "year": 2023,
                "source": "arxiv", "source_label": "arXiv (транспорт)", "url": f"https://arxiv.org/abs/id{i}",
                "score": 5.0 - i, "abstract": "text"} for i in range(1, top_k + 1)]
        return {"sources": src, "timings": {"search_ms": 120.0, "rerank_ms": 100.0}}

    def ask(self, query, top_k=4, year_from=None, year_to=None, source="all", llm="qwen"):
        res = self.search(query, top_k, year_from, year_to, source)
        res["timings"]["llm_s"] = None
        res.update({"answer": None, "cited": [], "invalid_citations": [], "refusal": False,
                    "llm": llm, "llm_model": "gpt-6-luna" if llm == "openai" else self.llm_model,
                    "llm_error": None, "cost_usd": 0.000232 if llm == "openai" else None})
        if not self.llm_ok:
            res["llm_error"] = "LLM недоступна: Ollama не запущена. Показаны только найденные статьи."
            return res
        res.update({"answer": "Ответ по статьям [1][2].", "cited": [1, 2]})
        res["timings"]["llm_s"] = 40.0
        return res


@pytest.fixture
def fake():
    return FakePipeline()


@pytest.fixture
def client(fake):
    with TestClient(create_app(fake)) as c:
        yield c


# ---------- работоспособность ----------
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["reranker"] == "ONNX INT8"
    assert "sha256:abc123def456" in data["model_version"]
    assert data["llm_available"] is True


def test_health_when_models_not_loaded():
    app = create_app(FakePipeline())
    app.state.pipeline, app.state.load_error = None, "FileNotFoundError: нет ONNX-модели"
    c = TestClient(app)              # без with — lifespan не запускается, модели не грузятся
    assert c.get("/health").status_code == 503
    r = c.post("/search", json={"query": "sleep apnea treatment"})
    assert r.status_code == 503
    assert "не загружены" in r.json()["error"]


# ---------- форма ответа ----------
def test_search_response_format(client, fake):
    r = client.post("/search", json={"query": "  traffic   flow forecasting ", "top_k": 3,
                                     "source": "arxiv", "year_from": 2021, "year_to": 2024})
    assert r.status_code == 200
    data = r.json()
    assert data["query"] == "traffic flow forecasting"          # лишние пробелы убраны
    assert len(data["sources"]) == 3
    assert [s["n"] for s in data["sources"]] == [1, 2, 3]
    assert {"title", "year", "url", "score", "abstract"} <= data["sources"][0].keys()
    assert data["timings"]["search_ms"] > 0 and data["timings"]["rerank_ms"] > 0
    assert fake.last_call == ("traffic flow forecasting", 3, 2021, 2024, "arxiv")   # фильтры дошли


def test_ask_response_format(client):
    r = client.post("/ask", json={"query": "how does shift work affect sleep"})
    assert r.status_code == 200
    data = r.json()
    assert len(data["sources"]) == 4                              # по умолчанию 4 статьи для LLM
    assert data["answer"].startswith("Ответ")
    assert data["cited"] == [1, 2] and data["invalid_citations"] == []
    assert data["timings"]["llm_s"] == 40.0


def test_ask_without_llm_still_returns_sources():
    with TestClient(create_app(FakePipeline(llm_ok=False))) as c:
        r = c.post("/ask", json={"query": "how does shift work affect sleep"})
    assert r.status_code == 200
    data = r.json()
    assert data["answer"] is None
    assert "Ollama" in data["llm_error"]
    assert len(data["sources"]) == 4


# ---------- валидация входа ----------
@pytest.mark.parametrize("body, field", [
    ({}, "query"),                                              # нет вопроса
    ({"query": ""}, "query"),                                   # пустой
    ({"query": "      "}, "query"),                             # одни пробелы
    ({"query": "12345 ?!"}, "query"),                           # нет букв
    ({"query": "x" * 501}, "query"),                            # слишком длинный
    ({"query": "sleep apnea", "top_k": 0}, "top_k"),
    ({"query": "sleep apnea", "top_k": 11}, "top_k"),
    ({"query": "sleep apnea", "top_k": "много"}, "top_k"),
    ({"query": "sleep apnea", "source": "wikipedia"}, "source"),
    ({"query": "sleep apnea", "year_from": 1999}, "year_from"),
])
def test_validation_errors(client, body, field):
    r = client.post("/search", json=body)
    assert r.status_code == 422
    data = r.json()
    assert data["error"].startswith("Некорректный запрос")
    assert field in [d["field"] for d in data["details"]]


def test_year_range_reversed(client):
    r = client.post("/search", json={"query": "sleep apnea", "year_from": 2024, "year_to": 2021})
    assert r.status_code == 422
    assert "года «по»" in r.json()["error"]


def test_query_text_not_logged(client, caplog):
    secret = "my secret question about insomnia"
    with caplog.at_level("INFO", logger="rag.api"):
        client.post("/search", json={"query": secret})
    assert "q_hash=" in caplog.text
    assert secret not in caplog.text                            # в логах нет текста вопроса


# ---------- метрики ----------
def test_metrics_count_requests(client):
    from prometheus_client import REGISTRY

    def value(name, **labels):
        return REGISTRY.get_sample_value(name, labels) or 0

    before = (value("rag_requests_total", endpoint="/ask", status="200"),
              value("rag_requests_total", endpoint="/search", status="422"),
              value("rag_llm_answers_total", result="ok"))
    client.post("/ask", json={"query": "sleep apnea treatment"})
    client.post("/search", json={"query": ""})
    assert value("rag_requests_total", endpoint="/ask", status="200") == before[0] + 1
    assert value("rag_requests_total", endpoint="/search", status="422") == before[1] + 1
    assert value("rag_llm_answers_total", result="ok") == before[2] + 1
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "rag_stage_seconds_bucket" in r.text and "rag_models_loaded 1.0" in r.text
    assert "sleep apnea" not in r.text                          # текста вопросов в метриках нет


# ---------- выбор модели ответа ----------
def test_ask_openai_switch(client):
    q = {"query": "how does shift work affect sleep"}
    assert client.post("/ask", json=q).json()["llm"] == "qwen"          # по умолчанию своя модель
    data = client.post("/ask", json={**q, "llm": "openai"}).json()
    assert data["llm_model"] == "gpt-6-luna" and data["cost_usd"] == 0.000232
    r = client.post("/ask", json={**q, "llm": "claude"})
    assert r.status_code == 422 and r.json()["details"][0]["field"] == "llm"
