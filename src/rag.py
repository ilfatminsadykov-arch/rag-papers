"""RAG-пайплайн для веб-приложения: модели загружаются один раз, дальше каждый запрос быстрый.

Шаги те же, что в ask.py и 6_evaluate.py:
  1. гибридный поиск (BM25 + e5/ChromaDB, взвешенный RRF) -> 100 кандидатов;
  2. реранкер в ONNX Runtime переставляет первые depth кандидатов;
  3. LLM пишет ответ по лучшим статьям со ссылками [n]: своя Qwen (Ollama) или GPT (OpenAI API).
Плюс фильтры по году и источнику (теме): применяются ДО поиска, к обоим поисковикам.
Без фильтров результат совпадает с оценённым на test (nDCG@10 = 0,847 для ONNX INT8).
"""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import requests

from llm import (DEFAULT_LLM, OLLAMA_URL, OPENAI_MODEL, LLMError, cited_numbers, generate, generate_openai,
                 is_refusal, openai_ready)
from reranker import ONNX_INT8_PATH, ONNX_OPT_PATH, OnnxReranker
from search import E5_MODEL, K_CANDIDATES, Retriever, fuse_rrf, load_hybrid_config, tokenize

RERANKER_CONFIG = "models/reranker_config.json"
SOURCE_LABEL = {"arxiv": "arXiv (транспорт)", "pubmed": "PubMed Central (сон)"}


def file_sha256(path, n=12):
    """Короткий хэш файла модели — по нему видно, какая именно версия модели загружена."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


def article_url(doc_id, source):
    return (f"https://arxiv.org/abs/{doc_id}" if source == "arxiv"
            else f"https://pmc.ncbi.nlm.nih.gov/articles/{doc_id}/")


def llm_available(model, timeout=2):
    """True, если Ollama отвечает и модель скачана (без завершения программы, в отличие от check_ollama)."""
    try:
        tags = [m["name"] for m in requests.get(f"{OLLAMA_URL}/api/tags", timeout=timeout).json()["models"]]
    except (requests.exceptions.RequestException, ValueError, KeyError):
        return False
    return any(t == model or t.split(":")[0] == model for t in tags)


class RAGPipeline:
    def __init__(self, llm_model=DEFAULT_LLM):
        # реранкер — только ONNX: по заданию приложение должно работать через ONNX Runtime
        if os.path.exists(ONNX_INT8_PATH):
            path, name = ONNX_INT8_PATH, "ONNX INT8"
        elif os.path.exists(ONNX_OPT_PATH):
            path, name = ONNX_OPT_PATH, "ONNX FP32"
        else:
            raise FileNotFoundError(f"Нет ONNX-модели реранкера ({ONNX_INT8_PATH}). "
                                    f"Сначала запустите: py src\\5_export_onnx.py")
        with open(RERANKER_CONFIG, encoding="utf-8") as f:
            self.depth = json.load(f)["depth"]
        self.reranker = OnnxReranker(path)
        self.reranker.score("warm up", ["warm up text"] * self.depth)   # первый вызов медленный

        self.r = Retriever()                       # фрагменты, BM25, e5, ChromaDB (+ прогрев)
        self.w_dense, self.rrf_k = load_hybrid_config()
        self.llm_model = llm_model

        ch = self.r.chunks
        self.years = ch["year"].to_numpy()
        self.sources = ch["source"].to_numpy()
        papers = pd.concat([pd.read_csv("data/papers_arxiv.csv", dtype={"doc_id": str}),
                            pd.read_csv("data/papers_pubmed.csv", dtype={"doc_id": str})])
        title = dict(zip(papers["doc_id"], papers["title"]))
        self.meta = {r.chunk_id: {"doc_id": r.doc_id, "year": int(r.year), "source": r.source,
                                  "title": title.get(r.doc_id, str(r.text).split(". ")[0])}
                     for r in ch.itertuples()}
        self.model_info = {
            "reranker": name,
            "reranker_file": os.path.basename(path),
            "reranker_sha256": file_sha256(path),
            "reranker_size_mb": round(os.path.getsize(path) / 2**20, 1),
            "rerank_depth": self.depth,
            "encoder": E5_MODEL,
            "hybrid": {"w_dense": self.w_dense, "rrf_k": self.rrf_k},
            "n_documents": len(ch),
        }

    # ---------- служебное ----------
    def info(self):
        return {**self.model_info, "llm_model": self.llm_model, "llm_available": llm_available(self.llm_model),
                "openai_model": OPENAI_MODEL, "openai_available": openai_ready()}

    def _mask(self, year_from, year_to, source):
        m = np.ones(len(self.years), dtype=bool)
        if year_from is not None:
            m &= self.years >= year_from
        if year_to is not None:
            m &= self.years <= year_to
        if source != "all":
            m &= self.sources == source
        return m

    @staticmethod
    def _chroma_where(year_from, year_to, source):
        cond = []
        if year_from is not None:
            cond.append({"year": {"$gte": int(year_from)}})
        if year_to is not None:
            cond.append({"year": {"$lte": int(year_to)}})
        if source != "all":
            cond.append({"source": source})
        if not cond:
            return None
        return cond[0] if len(cond) == 1 else {"$and": cond}

    # ---------- шаги 1–2: поиск + реранкер ----------
    def search(self, query, top_k=5, year_from=None, year_to=None, source="all"):
        t0 = time.perf_counter()
        mask = self._mask(year_from, year_to, source)
        n_allowed = int(mask.sum())
        if n_allowed == 0:
            return {"sources": [], "timings": {"search_ms": 0.0, "rerank_ms": 0.0}}
        k = min(K_CANDIDATES, n_allowed)

        # BM25 по всем статьям, неподходящие под фильтр получают -inf
        bm = self.r.bm25.get_scores(tokenize(query))
        bm[~mask] = -np.inf
        r_bm25 = [self.r.ids[i] for i in np.argsort(bm)[::-1][:k]]
        # e5 + ChromaDB с тем же фильтром по метаданным
        q = self.r.model.encode("query: " + query, normalize_embeddings=True)
        r_dense = self.r.col.query(query_embeddings=[q.tolist()], n_results=k, include=[],
                                   where=self._chroma_where(year_from, year_to, source))["ids"][0]
        cand = fuse_rrf(r_bm25, r_dense, self.w_dense, self.rrf_k)
        t_search = time.perf_counter() - t0

        # реранкер: оценки для первых depth кандидатов, сортировка по убыванию
        head = cand[:self.depth]
        t1 = time.perf_counter()
        scores = self.reranker.score(query, [self.r.text[c] for c in head])
        t_rerank = time.perf_counter() - t1
        order = np.argsort(-scores, kind="stable")

        out = []
        for n, i in enumerate(order[:top_k], start=1):
            cid = head[i]
            m = self.meta[cid]
            text = self.r.text[cid]
            abstract = text[len(m["title"]):].lstrip(". ") if text.startswith(m["title"]) else text
            out.append({"n": n, "chunk_id": cid, "doc_id": m["doc_id"], "title": m["title"],
                        "year": m["year"], "source": m["source"], "source_label": SOURCE_LABEL[m["source"]],
                        "url": article_url(m["doc_id"], m["source"]), "score": round(float(scores[i]), 3),
                        "abstract": abstract})
        return {"sources": out, "timings": {"search_ms": round(t_search * 1000, 1),
                                            "rerank_ms": round(t_rerank * 1000, 1)}}

    # ---------- шаг 3: ответ LLM ----------
    def ask(self, query, top_k=4, year_from=None, year_to=None, source="all", llm="qwen"):
        model = OPENAI_MODEL if llm == "openai" else self.llm_model
        res = self.search(query, top_k, year_from, year_to, source)
        res.update({"answer": None, "cited": [], "invalid_citations": [], "refusal": False,
                    "llm": llm, "llm_model": model, "llm_error": None, "cost_usd": None})
        res["timings"]["llm_s"] = None
        if not res["sources"]:
            res["llm_error"] = "Под выбранные фильтры не подходит ни одна статья."
            return res
        texts = [self.r.text[s["chunk_id"]] for s in res["sources"]]
        try:
            answer, stats = (generate_openai if llm == "openai" else generate)(query, texts, model)
        except LLMError as e:
            res["llm_error"] = f"{e} Показаны только найденные статьи."
            return res
        except requests.exceptions.ConnectionError:
            res["llm_error"] = "LLM недоступна: Ollama не запущена. Показаны только найденные статьи."
            return res
        except requests.exceptions.Timeout:
            res["llm_error"] = "LLM не ответила за отведённое время. Показаны только найденные статьи."
            return res
        except requests.exceptions.HTTPError as e:
            res["llm_error"] = (f"Ошибка Ollama ({e.response.status_code}). Проверьте, что модель скачана: "
                                f"ollama pull {self.llm_model}")
            return res
        cited = sorted(cited_numbers(answer))
        res.update({"answer": answer, "cited": cited,
                    "invalid_citations": [n for n in cited if not 1 <= n <= len(res["sources"])],
                    "refusal": is_refusal(answer), "cost_usd": stats.get("cost_usd")})
        res["timings"]["llm_s"] = round(stats["llm_s"], 1)
        return res
