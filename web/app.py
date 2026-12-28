"""Интерфейс приложения (Streamlit). Сам ничего не считает: отправляет запросы в API (src/api.py).

Запуск из корня проекта (API должно быть уже запущено):
  py -m streamlit run web/app.py
Откроется http://localhost:8501

Порядок работы: сначала /search (статьи видны сразу), потом /ask (ответ LLM).
Отвечает своя Qwen (на CPU около 50 с) или GPT через OpenAI API; переключатель в строке фильтров.
Ответы обеих моделей запоминаются, поэтому их можно сравнить, переключаясь туда и обратно.
"""
import html
import os
import re

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
TOPICS = {"обе": "all", "транспорт (arXiv)": "arxiv", "сон (PubMed Central)": "pubmed"}
EXAMPLES = ["how does shift work affect sleep quality",
            "graph neural networks for traffic flow forecasting",
            "does CPAP therapy improve cognitive function"]
WRITERS = {"qwen": "Qwen", "openai": "OpenAI", "none": "Без ответа"}   # кто пишет ответ
SOURCE_NAME = {"arxiv": "arXiv", "pubmed": "PubMed Central"}

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Onest:wght@400;500;600&family=Source+Serif+4:wght@400;600&display=swap');
:root { --green:#143d33; --ink:#17231f; --soft:#4b5f58; --red:#b3401f; --line:#c5d3cd;
        --serif:"Source Serif 4", Georgia, serif; }
.stApp, .stApp button, .stApp input, .stApp label, .stApp p,
div[data-testid="stPopoverBody"] * { font-family:"Onest", "Segoe UI", sans-serif; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1340px; padding:5.5rem 2rem 4rem; }
.topbar { position:fixed; top:0; left:0; right:0; z-index:1000; background:var(--green); color:#e9f2ee;
          padding:17px max(2rem, calc((100vw - 1276px)/2)); display:flex; justify-content:space-between; gap:24px;
          font-size:15px; }
.topbar b { font-weight:600; font-size:17px; }
.question { font:600 40px/1.18 var(--serif); letter-spacing:-.01em; color:var(--ink); overflow-wrap:anywhere;
            text-wrap:balance; }
.lead { color:var(--soft); font-size:17px; line-height:1.55; max-width:62ch; margin:10px 0 0; }
.answer { border-top:2px solid var(--green); padding-top:22px; }
.answer p { font:400 21px/1.52 var(--serif) !important; color:var(--ink); margin:0 0 16px; max-width:66ch; }
.answer a { color:var(--red); font:600 14px "Onest", sans-serif; vertical-align:7px; margin-left:3px;
            text-decoration:none; }
.answer a:hover, .answer a:focus-visible { text-decoration:underline; }
.src-head { font-weight:600; font-size:16px; margin-bottom:16px; }
.src { display:grid; grid-template-columns:30px minmax(0,1fr); margin-bottom:20px; scroll-margin-top:80px;
       padding:4px 6px; border-radius:6px; }
.src:target { background:#e2ebe6; }
.src > b { color:var(--red); font-weight:600; }
.src a { color:var(--ink); font-weight:600; font-size:16px; line-height:1.35; text-decoration:none; }
.src a:hover, .src a:focus-visible { text-decoration:underline; }
.src .meta { font-size:13.5px; color:var(--soft); margin-top:3px; }
.src summary { cursor:pointer; font-size:14px; color:var(--green); margin-top:5px; }
.src details div { font-size:14.5px; line-height:1.55; color:#33463f; margin-top:6px; }
.foot { font-size:13.5px; line-height:1.6; color:var(--soft); overflow-wrap:anywhere; }
div[data-testid="stPopover"] button { background:transparent; border:0; border-bottom:1px solid var(--green);
       border-radius:0; padding:0 2px; min-height:30px; color:var(--green); }
button[data-testid="stBaseButton-tertiary"] { color:var(--green); text-decoration:underline;
       text-underline-offset:4px; min-height:28px; padding:2px 0; }
@media (max-width:640px) { .question { font-size:30px; } .answer p { font-size:19px !important; } }
</style>"""

st.set_page_config(page_title="RAG по научным статьям", page_icon="📚", layout="wide",
                   initial_sidebar_state="collapsed")
st.html(CSS)
ss = st.session_state
ss.setdefault("req", None)       # параметры последнего вопроса
ss.setdefault("found", None)     # ответ /search
ss.setdefault("answers", {})     # ответы /ask: {"qwen": ..., "openai": ...}


# ---------- обращение к API ----------
@st.cache_data(ttl=15, show_spinner=False)
def health():
    try:
        return requests.get(f"{API_URL}/health", timeout=5).json()
    except (requests.exceptions.RequestException, ValueError):
        return None


def call_api(endpoint, body):
    """Возвращает (данные, None) или (None, понятное сообщение об ошибке)."""
    try:
        r = requests.post(f"{API_URL}{endpoint}", json=body, timeout=900)
        data = r.json()
    except requests.exceptions.ConnectionError:
        return None, f"Нет связи с API ({API_URL}). Запустите backend и повторите вопрос."
    except requests.exceptions.Timeout:
        return None, "API не ответило за 15 минут. Повторите вопрос."
    except ValueError:
        return None, f"API вернуло ошибку {r.status_code}. Подробности в окне, где запущен backend."
    if r.status_code != 200:
        return None, data.get("error", f"API вернуло ошибку {r.status_code}.")
    return data, None


def start(query):
    """Запоминает вопрос вместе с текущими фильтрами и сбрасывает прошлый результат."""
    ss.req = {"query": query, **filters}
    ss.found, ss.answers = None, {}


# ---------- оформление ----------
def answer_html(text, n_sources):
    """Текст LLM -> абзацы; [n] -> ссылка на источник справа. Текст экранируется."""
    text = html.escape(text.strip())
    text = re.sub(r"(\[\d+\])\.\s+(?=\S)", r"\1.\n", text)      # каждое утверждение со своей ссылкой — абзац
    text = re.sub(r"\s*((?:\[\d+\])+)([.,;:])", r"\2\1", text)   # знак препинания перед номером сноски
    text = re.sub(r"\[(\d+)\]", lambda m: f'<a href="#src-{m[1]}" target="_self">{m[1]}</a>'
                  if 1 <= int(m[1]) <= n_sources else m[0], text)
    return '<div class="answer">' + "".join(f"<p>{p}</p>" for p in text.split("\n") if p.strip()) + "</div>"


def sources_html(sources, cited):
    out = f'<div class="src-head">Источники: {len(sources)}</div>'
    for s in sources:
        used = ", есть в ответе" if s["n"] in cited else ""
        score = f"{s['score']:.1f}".replace(".", ",").replace("-", "−")
        out += (f'<div class="src" id="src-{s["n"]}"><b>{s["n"]}</b><div>'
                f'<a href="{html.escape(s["url"])}" target="_blank" rel="noopener">{html.escape(s["title"])}</a>'
                f'<div class="meta">{SOURCE_NAME[s["source"]]}, {s["year"]}, оценка {score}{used}</div>'
                f'<details><summary>Аннотация</summary><div>{html.escape(s["abstract"])}</div></details>'
                f'</div></div>')
    return out


# ---------- шапка ----------
h = health()
state = ("API не запущено" if h is None else "Модели не загружены" if h.get("status") != "ok"
         else "Работает" if h["llm_available"] or h.get("openai_available") else "Работает без LLM")
st.html(f'<div class="topbar"><b>RAG по научным статьям</b><span>{state}</span></div>')

left, right = st.columns([60, 40], gap="large")

with left:
    title_box = st.container()

    # --- фильтры: строка с выпадающими окошками ---
    with st.container(horizontal=True, gap="medium"):
        topic = ss.get("topic", "обе")
        years = ss.get("years", (2020, 2025))
        with st.popover(f"Тема: {topic}"):
            st.radio("Где искать", list(TOPICS), key="topic")
        with st.popover(f"Годы: {years[0]}–{years[1]}"):
            st.slider("Годы публикации", 2020, 2025, (2020, 2025), key="years")
        with st.popover(f"Статей: {ss.get('top_k', 4)}"):
            st.slider("Сколько статей показать", 1, 10, 4, key="top_k")
        writer = st.segmented_control("Кто пишет ответ", list(WRITERS), default="qwen", key="writer",
                                      format_func=WRITERS.get, label_visibility="collapsed") or "none"
    filters = {"source": TOPICS[ss.topic], "year_from": ss.years[0], "year_to": ss.years[1],
               "top_k": ss.top_k}

    result_box = st.container()

    # --- поле вопроса: под ответом, как «следующий вопрос» ---
    with st.form("ask", clear_on_submit=True, border=False):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.text_input("Вопрос по-английски" if ss.req is None else "Другой вопрос", key="q", max_chars=500,
                          placeholder="how does shift work affect sleep quality")
            st.form_submit_button("Найти", type="primary", on_click=lambda: start(ss.q))
    examples_box = st.empty()        # очищается сразу после вопроса, а не после ответа LLM
    if ss.req is not None:
        examples_box.empty()
    else:
        with examples_box.container(gap="xsmall"):
            st.caption("Примеры вопросов")
            for ex in EXAMPLES:
                st.button(ex, type="tertiary", on_click=start, args=(ex,))

# ---------- начальный экран ----------
if ss.req is None:
    title_box.html('<div class="question">Спросите о транспорте или сне</div><p class="lead">Система найдёт '
                   'подходящие статьи среди 3000 публикаций arXiv и PubMed Central за 2020–2025 годы и напишет '
                   'ответ на русском со ссылками на них.</p>')
    if h is None:
        result_box.error(f"Нет связи с API ({API_URL}). Запустите backend и обновите страницу.")
    elif h.get("status") != "ok":
        result_box.error(f"Модели не загружены: {h.get('error')}")
    elif not h["llm_available"]:
        result_box.warning("Ollama не запущена: статьи найдутся, но Qwen не ответит.")
    st.stop()

# ---------- результат ----------
req = ss.req
query = req["query"].strip()
title_box.html(f'<div class="question">{html.escape(query[:1].upper() + query[1:]) or "Пустой вопрос"}</div>')
src_box = right.empty()

with result_box:
    if req != {"query": req["query"], **filters}:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.write("Фильтры изменились.")
            st.button("Искать заново", on_click=start, args=(req["query"],))
    # шаг 1: статьи
    if ss.found is None:
        with st.spinner("Ищу статьи"):
            data, err = call_api("/search", req)
        if err:
            st.error(err)
            st.stop()
        ss.found = data
    sources = ss.found["sources"]
    if not sources:
        st.info("Под эти фильтры не подходит ни одна статья. Расширьте годы или тему.")
        st.stop()
    answer = ss.answers.get(writer)
    src_box.html(sources_html(sources, set((answer or {}).get("cited", []))))

    if re.search("[а-яё]", query.lower()):
        st.warning("Статьи на английском, и по русским вопросам поиск работает хуже: nDCG@10 0,27 против 0,85. "
                   "Лучше задать вопрос по-английски.")

    # шаг 2: ответ LLM
    if writer != "none":
        if answer is None:
            wait = "Qwen пишет ответ, около минуты" if writer == "qwen" else "OpenAI пишет ответ"
            with st.spinner(wait):
                data, err = call_api("/ask", {**req, "llm": writer})
            if err:
                st.error(err)
                st.stop()
            answer = data
            if not data["llm_error"]:        # ошибку не запоминаем, чтобы можно было повторить
                ss.answers[writer] = data
            src_box.html(sources_html(sources, set(data["cited"])))
        a = answer
        if a["llm_error"]:
            st.warning(a["llm_error"])
        else:
            st.html(answer_html(a["answer"], len(sources)))
            if a["invalid_citations"]:
                st.warning(f"В ответе есть ссылки на источники, которых нет: {a['invalid_citations']}")
            elif not a["cited"] and not a["refusal"]:
                st.warning("В ответе нет ссылок на источники. Проверьте его по статьям справа.")

    t = (answer or ss.found)["timings"]
    line = f"Поиск {t['search_ms']:.0f} мс, реранкер {t['rerank_ms']:.0f} мс"
    if t.get("llm_s") is not None:
        line += f", ответ {t['llm_s']:.1f} с".replace(".", ",") + f" ({html.escape(answer['llm_model'])})"
    if answer and answer.get("cost_usd"):
        line += f"<br>Цена ответа: {answer['cost_usd'] * 100:.3f} цента".replace(".", ",")
    st.html(f'<div class="foot">{line}<br>Реранкер: {html.escape(ss.found["model_version"])}</div>')
