"""Языковая модель (LLM): общая часть для ask.py и 9_eval_answers.py.

LLM запускается локально через Ollama (бесплатно, без интернета): https://ollama.com
Модель получает вопрос и аннотации найденных статей с номерами [1]..[n] и пишет ответ
на русском только по ним, со ссылками на номера. Если ответа в статьях нет — фраза отказа.
"""
import os
import re
import time

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_LLM = "qwen3.5:4b"
REFUSAL = "В найденных статьях нет ответа на этот вопрос."
SYSTEM = f"""You answer questions about scientific papers using ONLY the numbered abstracts provided.
Rules:
- Answer in Russian, 3-6 sentences, plain text.
- After every claim cite its source number in square brackets, e.g. [1] or [2][3].
- Use only facts stated in the abstracts. Do not add outside knowledge, do not invent numbers.
- If the abstracts do not contain the answer, reply exactly: {REFUSAL}"""


def check_ollama(model):
    """Проверяет, что Ollama запущена и модель скачана; иначе завершает программу с подсказкой."""
    try:
        tags = [m["name"] for m in requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()["models"]]
    except requests.exceptions.RequestException:
        raise SystemExit("Ollama не отвечает. Установите её с https://ollama.com и запустите (значок в трее).")
    if not any(t == model or t.split(":")[0] == model for t in tags):
        raise SystemExit(f"Модель {model} не скачана. Выполните: ollama pull {model}\nСкачанные модели: {tags}")


def generate(question, texts, model=DEFAULT_LLM):
    """Ответ LLM по списку текстов статей. Возвращает (ответ, статистика)."""
    context = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1))
    body = {"model": model, "stream": False, "think": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Abstracts:\n{context}\n\nQuestion: {question}"}]}
    t0 = time.perf_counter()
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=600)
    if resp.status_code == 400 and "think" in resp.text:      # модель без режима рассуждений
        body.pop("think")
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=600)
    resp.raise_for_status()
    out = resp.json()
    stats = {"llm_s": time.perf_counter() - t0,
             "prompt_tokens": out.get("prompt_eval_count", 0), "output_tokens": out.get("eval_count", 0),
             "prompt_tok_s": out.get("prompt_eval_count", 0) / max(out.get("prompt_eval_duration", 1) / 1e9, 1e-9),
             "gen_tok_s": out.get("eval_count", 0) / max(out.get("eval_duration", 1) / 1e9, 1e-9)}
    return out["message"]["content"].strip(), stats


def cited_numbers(answer):
    """Номера источников, на которые ссылается ответ: "[1][3]" -> {1, 3}."""
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


def is_refusal(answer):
    return "нет ответа" in answer.lower()
