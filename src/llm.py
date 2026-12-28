"""Языковая модель (LLM): общая часть для приложения, ask.py и 9_eval_answers.py.

Два варианта, промпт у них одинаковый:
  generate        — Qwen3.5 4B на своём компьютере через Ollama (бесплатно, без интернета): https://ollama.com
  generate_openai — GPT-6 Luna через OpenAI API (платно, нужен ключ в файле .env, см. .env.example)
Модель получает вопрос и аннотации найденных статей с номерами [1]..[n] и пишет ответ
на русском только по ним, со ссылками на номера. Если ответа в статьях нет — фраза отказа.
"""
import os
import re
import time
from pathlib import Path

# Антивирус может подменять сертификаты: берём их из хранилища Windows. Нужно до import requests.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_LLM = "qwen3.5:4b"


def read_openai_env(path=Path(__file__).resolve().parents[1] / ".env"):
    """Берёт из .env только строки OPENAI_*. Файл проекта важнее переменных Windows: там бывает ключ другой программы."""
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.strip().partition("=")
            value = value.strip().strip("\"'")
            if sep and value and name.strip().startswith("OPENAI_"):
                os.environ[name.strip()] = value


read_openai_env()
OPENAI_URL = "https://api.openai.com/v1/responses"
OPENAI_MODEL = os.environ.get("OPENAI_MODEL") or "gpt-6-luna"
OPENAI_PRICES = {"gpt-6-luna": (0.10, 0.50)}   # $ за 1 млн токенов: вход, ответ (24.12.2026)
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


def user_prompt(question, texts):
    context = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1))
    return f"Abstracts:\n{context}\n\nQuestion: {question}"


def generate(question, texts, model=DEFAULT_LLM):
    """Ответ Qwen (Ollama) по списку текстов статей. Возвращает (ответ, статистика)."""
    body = {"model": model, "stream": False, "think": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user_prompt(question, texts)}]}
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


class LLMError(Exception):
    """Ошибка внешней LLM с текстом, который можно показать пользователю."""


def openai_ready():
    """Задан ли ключ. Сам ключ никуда не выводится."""
    return bool(os.environ.get("OPENAI_API_KEY"))


def generate_openai(question, texts, model=OPENAI_MODEL):
    """Ответ GPT через OpenAI API. Возвращает (ответ, статистика с ценой запроса)."""
    if not openai_ready():
        raise LLMError("Не задан ключ OpenAI. Впишите OPENAI_API_KEY в файл .env и перезапустите API.")
    body = {"model": model, "instructions": SYSTEM, "input": user_prompt(question, texts),
            "reasoning": {"effort": "none"},   # рассуждения платные, для пересказа аннотаций не нужны
            "max_output_tokens": 1000, "store": False}
    t0 = time.perf_counter()
    try:
        resp = requests.post(OPENAI_URL, json=body, timeout=60,
                             headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    except requests.exceptions.Timeout:
        raise LLMError("OpenAI не ответил за минуту.") from None
    except requests.exceptions.SSLError:
        raise LLMError("OpenAI: не прошла проверка сертификата, обычно из-за антивируса или VPN.") from None
    except requests.exceptions.ProxyError:
        raise LLMError("OpenAI: не отвечает прокси, указанный в настройках системы.") from None
    except requests.exceptions.ConnectionError:
        raise LLMError("Нет связи с OpenAI: соединение не установлено или сброшено сетью.") from None
    except (requests.exceptions.RequestException, ValueError):   # сюда же ключ с русскими буквами
        raise LLMError("Ключ OpenAI в файле .env записан неверно: в нём лишние символы.") from None
    try:
        out = resp.json()
    except ValueError:
        out = {}
    if resp.status_code != 200:
        err = out.get("error")
        code = (err.get("code") if isinstance(err, dict) else None) or resp.status_code
        text = {401: "ключ неверный или отозван",
                403: "доступ запрещён: из этой страны OpenAI API недоступен или у ключа нет прав",
                404: f"модель {model} недоступна для этого ключа",
                429: "закончились деньги на счёте или превышен лимит запросов"}.get(resp.status_code, "запрос не выполнен")
        raise LLMError(f"OpenAI: {text} ({code}).")
    answer = "".join(c.get("text", "") for item in out.get("output", []) if item.get("type") == "message"
                     for c in item.get("content", []) if c.get("type") == "output_text").strip()
    if not answer:
        raise LLMError("OpenAI вернул пустой ответ.")
    usage = out.get("usage") or {}
    n_in, n_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    price = OPENAI_PRICES.get(model)
    return answer, {"llm_s": time.perf_counter() - t0, "prompt_tokens": n_in, "output_tokens": n_out,
                    "cost_usd": (n_in * price[0] + n_out * price[1]) / 1e6 if price and usage else None}


def cited_numbers(answer):
    """Номера источников, на которые ссылается ответ: "[1][3]" -> {1, 3}."""
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


def is_refusal(answer):
    return "нет ответа" in answer.lower()
