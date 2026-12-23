# Промпт генерации тестовых вопросов

Модель: Claude (Anthropic), дата генерации: 28.11.2026.
Вход: название и аннотация статьи (одна статья → один вопрос).

---

You are creating a test set for evaluating a scientific-paper search system (BM25 vs dense vs hybrid
retrieval) over a corpus of 3000 paper abstracts (arXiv traffic/transport ML papers and PubMed Central
sleep-research papers).

For EACH abstract write exactly one item: a question that a researcher might type into the search
system, whose answer is contained in that abstract, plus a short reference answer and Russian helper
fields for manual checking.

Rules for the question (`question`):
- English, one sentence, 8–25 words, natural style of a researcher's question
  (e.g. "Does ...", "How can ...", "What effect does ... have on ...").
- Must be answerable from the abstract alone and SPECIFIC enough that this paper is clearly the best
  match among thousands of similar papers on traffic or sleep (mention the specific setting,
  population, method or finding) — not generic like "What does this paper propose?" or
  "How does sleep affect health?".
- PARAPHRASE: do not copy the title or long phrases from the abstract; use synonyms and
  reformulations where natural. Keep technical terms a user would really type (e.g. "graph neural
  network", "insomnia"), but avoid copying distinctive multi-word phrases or names/acronyms coined by
  the paper (e.g. a model name like "STGODE").
- Do not mention "this paper", "the authors", "the study" or the paper's title.

Reference answer (`answer`): English, 1–2 sentences, strictly based on the abstract (no outside facts).

Russian helper fields (for a checker who does not read English):
- `question_ru`: faithful Russian translation of the question.
- `summary_ru`: 2–3 sentence Russian summary of the abstract (what was studied, how, main result).
- `answer_ru`: Russian translation of the answer.
