"""Backend веб-приложения: FastAPI + ONNX Runtime + Pydantic.

Эндпоинты:
  GET  /health   состояние сервиса, версия модели, доступна ли LLM
  POST /search   поиск статей (гибрид + реранкер ONNX), ~0,3 с
  POST /ask      то же + ответ LLM со ссылками [n]: "llm": "qwen" (своя, ~50 с на CPU) или "openai" (GPT, нужен ключ)
  GET  /metrics  метрики для Prometheus (см. metrics.py)
  GET  /docs     автоматическая документация (Swagger), можно отправлять запросы из браузера

Запуск (из корня проекта):
  py -m uvicorn api:app --app-dir src --port 8000
Пример:
  curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d "{\\"query\\": \\"shift work and sleep quality\\", \\"top_k\\": 3}"

Логи пишутся в logs/requests.log: время, эндпоинт, длина вопроса и его хэш, фильтры, время работы, статус.
Сам текст вопроса НЕ сохраняется (требование «логирование без персональных данных»).
"""
import hashlib
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator, model_validator

import metrics

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)   # пути вида data/... считаются от корня проекта

APP_VERSION = "1.1.0"
YEAR_MIN, YEAR_MAX = 2020, 2025   # годы статей в корпусе

# ---------- логирование ----------
LOG_DIR = Path(os.environ.get("LOG_DIR", "logs"))
LOG_DIR.mkdir(exist_ok=True)
log = logging.getLogger("rag.api")
if not log.handlers:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(LOG_DIR / "requests.log", encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)


def query_hash(q):
    return hashlib.sha256(q.encode("utf-8")).hexdigest()[:10]


# ---------- схемы запросов и ответов (Pydantic) ----------
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500, description="вопрос, лучше по-английски",
                       examples=["how does shift work affect sleep quality"])
    top_k: int = Field(5, ge=1, le=10, description="сколько статей вернуть")
    year_from: Optional[int] = Field(None, ge=YEAR_MIN, le=YEAR_MAX)
    year_to: Optional[int] = Field(None, ge=YEAR_MIN, le=YEAR_MAX)
    source: Literal["all", "arxiv", "pubmed"] = Field("all", description="arxiv = транспорт, pubmed = сон")

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v):
        v = " ".join(v.split())   # убираем лишние пробелы и переводы строк
        if len(v) < 3:
            raise ValueError("вопрос пустой или слишком короткий")
        if not any(ch.isalpha() for ch in v):
            raise ValueError("в вопросе нет ни одной буквы")
        return v

    @model_validator(mode="after")
    def years_in_order(self):
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("год «с» больше года «по»")
        return self


class AskRequest(SearchRequest):
    top_k: int = Field(4, ge=1, le=10, description="сколько статей отдать LLM")
    llm: Literal["qwen", "openai"] = Field("qwen", description="кто пишет ответ: своя Qwen или OpenAI API")


class Source(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    title: str
    year: int
    source: str
    source_label: str
    url: str
    score: float = Field(description="оценка реранкера (чем больше, тем релевантнее)")
    abstract: str


class Timings(BaseModel):
    search_ms: float
    rerank_ms: float
    llm_s: Optional[float] = None


class SearchResponse(BaseModel):
    query: str
    sources: list[Source]
    timings: Timings
    model_version: str


class AskResponse(SearchResponse):
    answer: Optional[str]
    cited: list[int] = Field(description="номера источников, на которые ссылается ответ")
    invalid_citations: list[int] = Field(description="ссылки на несуществующие номера (признак галлюцинации)")
    refusal: bool = Field(description="LLM ответила, что в статьях нет ответа")
    llm: str
    llm_model: str
    llm_error: Optional[str]
    cost_usd: Optional[float] = Field(description="цена ответа OpenAI в долларах; для своей модели null")


FIELD_RU = {"query": "вопрос", "top_k": "число статей", "year_from": "год с", "year_to": "год по",
            "source": "источник", "llm": "модель ответа"}


def error_ru(err):
    """Понятное сообщение об ошибке валидации на русском."""
    t, ctx = err["type"], err.get("ctx", {})
    if t == "string_too_short":
        return f"слишком короткий (минимум {ctx.get('min_length')} символа)"
    if t == "string_too_long":
        return f"слишком длинный (максимум {ctx.get('max_length')} символов)"
    if t == "greater_than_equal":
        return f"должно быть не меньше {ctx.get('ge')}"
    if t == "less_than_equal":
        return f"должно быть не больше {ctx.get('le')}"
    if t == "literal_error":
        return f"допустимые значения: {ctx.get('expected')}"
    if t == "missing":
        return "обязательное поле"
    if t in ("int_parsing", "int_type", "int_from_float"):
        return "должно быть целым числом"
    if t == "value_error":
        return str(ctx.get("error", err["msg"]))
    return err["msg"]


# ---------- приложение ----------
def create_app(pipeline=None):
    """pipeline=None — загрузить настоящие модели при старте; в тестах передаётся заглушка."""

    @asynccontextmanager
    async def lifespan(app):
        if app.state.pipeline is None:
            t0 = time.perf_counter()
            try:
                from rag import RAGPipeline
                app.state.pipeline = RAGPipeline()
                log.info("модели загружены за %.1f с: %s", time.perf_counter() - t0,
                         app.state.pipeline.model_info)
            except Exception as e:   # сервис стартует, но /health покажет ошибку, а поиск вернёт 503
                app.state.load_error = f"{type(e).__name__}: {e}"
                log.error("модели не загружены: %s", app.state.load_error)
        yield

    app = FastAPI(title="RAG по научным статьям", version=APP_VERSION, lifespan=lifespan,
                  description="Гибридный поиск BM25 + e5, реранкер MiniLM (ONNX), ответ LLM со ссылками.")
    app.state.pipeline = pipeline
    app.state.load_error = None

    def model_version(info):
        return f"{info['reranker']} {info['reranker_file']} sha256:{info['reranker_sha256']}"

    def log_request(endpoint, req, status, **extra):
        filters = f"source={req.source},years={req.year_from}-{req.year_to},top_k={req.top_k}"
        parts = " ".join(f"{k}={v}" for k, v in extra.items())
        log.info("%s status=%s q_len=%d q_hash=%s %s %s", endpoint, status, len(req.query),
                 query_hash(req.query), filters, parts)

    def unavailable():
        return JSONResponse(status_code=503, content={
            "error": "Модели не загружены, сервис не готов", "details": app.state.load_error})

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        """Считает запросы и их время для Prometheus; status 500 — необработанная ошибка."""
        path = request.url.path
        if path not in metrics.ENDPOINTS:
            return await call_next(request)
        t0, status = time.perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metrics.REQUESTS.labels(path, str(status)).inc()
            metrics.REQUEST_TIME.labels(path).observe(time.perf_counter() - t0)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        metrics.MODELS_LOADED.set(app.state.pipeline is not None)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = []
        for err in exc.errors():
            field = next((str(x) for x in reversed(err["loc"]) if x not in ("body",) and isinstance(x, str)), "")
            details.append({"field": field, "message": error_ru(err)})
        text = "; ".join(f"{FIELD_RU.get(d['field'], d['field'] or 'запрос')}: {d['message']}" for d in details)
        log.info("%s status=422 errors=%s", request.url.path, [d["field"] for d in details])
        return JSONResponse(status_code=422, content={"error": f"Некорректный запрос — {text}",
                                                      "details": details})

    @app.get("/health")
    def health():
        p = app.state.pipeline
        if p is None:
            return JSONResponse(status_code=503, content={
                "status": "error", "app_version": APP_VERSION, "error": app.state.load_error or "загрузка"})
        info = p.info()
        return {"status": "ok", "app_version": APP_VERSION, "model_version": model_version(info), **info}

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest):
        p = app.state.pipeline
        if p is None:
            return unavailable()
        res = p.search(req.query, req.top_k, req.year_from, req.year_to, req.source)
        metrics.record_search(res)
        log_request("/search", req, 200, n=len(res["sources"]), **res["timings"])
        return {"query": req.query, "model_version": model_version(p.model_info), **res}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        p = app.state.pipeline
        if p is None:
            return unavailable()
        res = p.ask(req.query, req.top_k, req.year_from, req.year_to, req.source, req.llm)
        metrics.record_search(res)
        metrics.record_answer(res)
        log_request("/ask", req, 200, n=len(res["sources"]), llm=req.llm, llm_ok=res["llm_error"] is None,
                    refusal=res["refusal"], invalid_cit=len(res["invalid_citations"]), **res["timings"])
        return {"query": req.query, "model_version": model_version(p.model_info), **res}

    return app


app = create_app()
