# Промпт генерации «коротких» тестовых вопросов (второй набор)

Модель: Claude (Anthropic), дата генерации: 28.11.2026.
Те же 300 тестовых статей, что и в первом наборе; одна статья → один короткий вопрос.
Цель: приблизить вопросы к реальным запросам пользователя (короткие, без уникальных деталей статьи),
чтобы тест был сложнее и различия между методами поиска были заметнее.

---

Write ONE short search query for each abstract, the way a real user would type it into a search box
of a scientific-paper search engine.

Rules (`question_short`):
- English, 4–10 words. A short question or a keyword-style query are both fine
  (e.g. "does exercise help sleep in older adults", "predicting pedestrian paths in crowds").
- Medium specificity: name the topic plus ONE key aspect (population, task or outcome), so that this
  abstract is a good answer — but do NOT include rare details that only this paper has: no model or
  dataset names, no acronyms coined by the paper, no numbers, no countries/cities/institutions,
  no drug brand names, no list of many keywords.
- Prefer everyday or general wording over the abstract's exact terms when a user would naturally
  say it differently (e.g. "belly breathing" vs "diaphragmatic breathing", "car following" is fine).
- Do not copy the title or a phrase of 4+ consecutive words from the abstract.
- `question_short_ru`: faithful Russian translation of the query.

---

## Вопросы для val и train (11.12.2026)

Тем же промптом (без перевода на русский) сгенерированы вопросы для 300 val- и 2400 train-статей:
`val_part01–03_short.json`, `train_part01–24_short.json`, сборка — `merge_val_train.py`.

Автоматическая проверка правил (длина 4–10 слов, нет общих с аннотацией фраз из 4+ слов подряд):
- val: 76 вопросов нарушали правила и были переписаны → 0 нарушений (val используется для подбора
  параметров, поэтому должен быть похож на test);
- train: части 07–09 и 23–24 были написаны только по началу аннотации (слишком близко к названию)
  и сгенерированы заново по полному тексту; в остальных частях осталось 229 вопросов с общей
  фразой и 150 длиннее 10 слов — для обучающих данных это допустимый шум, не исправлялось.

| Набор | Вопросов | Слов в среднем | Совпадение слов с аннотацией | ... с названием | Нарушений |
|---|---|---|---|---|---|
| test | 300 | 7,1 | 0,63 | 0,36 | 0 |
| val | 300 | 8,6 | 0,64 | 0,32 | 0 |
| train | 2400 | 8,7 | 0,68 | 0,38 | 229 фраз, 150 длинных |
