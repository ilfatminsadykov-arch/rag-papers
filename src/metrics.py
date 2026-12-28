"""Метрики сервиса для Prometheus. API отдаёт их по адресу GET /metrics, графики рисует Grafana.

Counter   — счётчик, только растёт (запросы, ошибки);
Histogram — распределение времени, по нему считаются p50 и p95;
Gauge     — текущее значение (загружены модели или нет).
Память и CPU процесса (process_*) библиотека на Linux добавляет сама.
Текст вопросов в метрики не попадает.
"""
from prometheus_client import Counter, Gauge, Histogram

ENDPOINTS = ("/search", "/ask")   # считаем только запросы пользователя, без /health и /metrics
TIME_BUCKETS = (.025, .05, .1, .15, .2, .3, .5, .75, 1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 300, 600)

REQUESTS = Counter("rag_requests_total", "Число запросов", ["endpoint", "status"])
REQUEST_TIME = Histogram("rag_request_seconds", "Время запроса целиком, с", ["endpoint"], buckets=TIME_BUCKETS)
STAGE_TIME = Histogram("rag_stage_seconds", "Время одного шага, с", ["stage"], buckets=TIME_BUCKETS)
ANSWERS = Counter("rag_llm_answers_total", "Ответы LLM: ok, refusal (отказ), error (LLM недоступна)", ["result"])
BAD_CITATIONS = Counter("rag_invalid_citations_total", "Ссылки LLM на несуществующий номер статьи")
TOP_SCORE = Histogram("rag_top_score", "Оценка реранкера у лучшей статьи",
                      buckets=(-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12))
MODELS_LOADED = Gauge("rag_models_loaded", "1 — модели загружены, 0 — нет")

# заранее создаём ряды с нулём, чтобы графики не были пустыми до первого запроса
for e in ENDPOINTS:
    for status in ("200", "422", "500", "503"):   # иначе первая ошибка не видна на графике
        REQUESTS.labels(e, status)
    REQUEST_TIME.labels(e)
for s in ("search", "rerank", "llm", "llm_openai"):   # llm — своя Qwen
    STAGE_TIME.labels(s)
for r in ("ok", "refusal", "error"):
    ANSWERS.labels(r)


def record_search(res):
    """Время поиска и реранкера, оценка лучшей статьи."""
    if not res["sources"]:
        return
    STAGE_TIME.labels("search").observe(res["timings"]["search_ms"] / 1000)
    STAGE_TIME.labels("rerank").observe(res["timings"]["rerank_ms"] / 1000)
    TOP_SCORE.observe(res["sources"][0]["score"])


def record_answer(res):
    """Результат LLM. Если под фильтры не подошла ни одна статья, LLM не вызывалась — не считаем."""
    if not res["sources"]:
        return
    if res["llm_error"]:
        ANSWERS.labels("error").inc()
        return
    ANSWERS.labels("refusal" if res["refusal"] else "ok").inc()
    BAD_CITATIONS.inc(len(res["invalid_citations"]))
    STAGE_TIME.labels("llm_openai" if res["llm"] == "openai" else "llm").observe(res["timings"]["llm_s"])
