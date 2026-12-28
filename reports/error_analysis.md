# Разбор ошибок (тест, 300 коротких вопросов)

Ошибка = правильная статья не на 1-м месте после реранкера. Всего 74 (25 %):
реранкер не поднял до 1 — 33, реранкер опустил — 23, не найдена поиском (нет в топ-10 гибрида) — 18.
arXiv 46, PubMed 28. Статья на 1-м месте вместо правильной из того же источника в 99 % ошибок.

Вручную разобраны 18 ошибок: все три типа, оба источника. Категории:

| Категория | Что происходит | Случаев из 18 |
|---|---|---|
| A. Другая статья тоже отвечает | на 1-м месте статья, которая отвечает на короткий вопрос не хуже правильной; по разметке это ошибка, по смыслу нет | 7 |
| B. Разные слова | в вопросе бытовые слова, в статье термин (bruxism, DSWPD, Long COVID, transfer learning) | 6 |
| C. Ключевое глубоко в тексте / вопрос из нескольких частей | главное для вопроса не в названии и не в начале аннотации, или статья-конкурент покрывает только часть вопроса | 2 |
| D. Шум корпуса | статья arXiv не о транспорте: «traffic» = сетевой трафик, данные устройств | 2 |
| E. Буквальное совпадение слов | реранкер выбирает статью, в названии которой есть слова вопроса | 1 (+ вторичная причина ещё в 2) |

| № | Источник | Тип | Гибрид → итог | Вопрос | Правильная статья | На 1-м месте | Категория, причина |
|---|---|---|---|---|---|---|---|
| 5 | arXiv | опустил | 1 → 2 | bidirectional recurrent network for city traffic volume forecasting | An Effective Dynamic Spatio-temporal Framework… | Traffic Volume Prediction using Memory-Based RNN (LSTM, GRU) | A + E: конкурент тоже о рекуррентных сетях для прогноза объёма трафика, слова «traffic volume», «recurrent» прямо в названии |
| 38 | arXiv | не поднял | 6 → 2 | graph attention model for predicting traffic flow | STCGAT: Spatio-temporal Causal Graph Attention Network… | STGAtt: Spatial-Temporal Unified Graph Attention Network… | A: обе статьи — графовое внимание для прогноза потока |
| 59 | arXiv | не найдена | 19 | winning solution for traffic state forecasting competition | Transposed VAE… (Traffic4cast 2022) | Solving Traffic4Cast Competition with U-Net… (2021) | A: оба — решения одного соревнования разных лет |
| 171 | PubMed | не поднял | 2 → 2 | diabetes drug for sleep apnea patients | Effects of metformin… in OSA | GLP-1 receptor agonists for OSA… | A: GLP-1 — тоже препарат от диабета; вопрос подходит к обеим |
| 209 | PubMed | не поднял | 4 → 4 | neural network for automatic sleep stage scoring | MultiSEss: Automatic Sleep Staging Model… | Automated sleep stage scoring employing a reasoning mechanism… | A: обе — автоматическое определение стадий сна |
| 247 | PubMed | не найдена | 64 | how much sleep do young adults need for brain health | Sleep duration… white matter… in healthy adults | Suboptimal Sleep Duration… Brain Health Profiles… | A: конкурент тоже о длительности сна и здоровье мозга (в названии «brain health») |
| 272 | PubMed | не поднял | 8 → 8 | autoimmune encephalitis in children | Phenotypic Spectrum of CASPR2 and LGI1 Antibodies… in Children | CASPR2 antibody associated neurological syndromes in children | A: обе об одном типе аутоиммунных синдромов у детей |
| 155 | PubMed | не найдена | 37 | why teenagers sleep and wake late | Delayed sleep–wake phase disorder… young generation | Circadian Phase Advances… Adolescents… Late Bedtimes | B: в статье термин DSWPD, в вопросе бытовое описание |
| 233 | PubMed | не поднял | 9 → 4 | does teeth grinding affect snoring | Sleep bruxism as a protective factor in primary snoring | Dental occlusion characteristics in subjects with bruxism | B: «teeth grinding» = bruxism, реранкер дал правильной −7,5 |
| 46 | arXiv | не найдена | 44 | using self-driving cars to smooth highway congestion | Virtual Rings on Highways: Traffic Control by Connected Automated Vehicles | Self-Regulating Cars: Automating Traffic Control… | B (+A): «connected automated vehicles», «traffic control» вместо слов вопроса |
| 33 | arXiv | не найдена | 29 | adapting traffic forecasts to new cities and time periods | Learning to Transfer for Traffic Forecasting via Multi-task Learning | A Predictive and Optimization Approach for Enhanced Urban Mobility… | B: в статье «transfer», «distribution shift», в вопросе «adapting to new cities» |
| 188 | PubMed | не найдена | 11 | how work schedules shape sleep timing | Sleep patterns, social habits, and environmental cues… Spain | A detection method for latent circadian rhythm sleep-wake disorder | B: «social habits», «circadian desynchronization» вместо «work schedules» |
| 226 | PubMed | опустил | 4 → 8 | sleep complaints after viral infection lingering symptoms | Sleep Disorders in Long COVID… Questionnaire | Post-COVID-19 Condition: Where Are We Now? | B (+A): «lingering symptoms after viral infection» = Long COVID; конкурент — общий обзор, где сон упомянут |
| 152 | PubMed | не поднял | 6 → 5 | sleep, screen time and behavior in young children | Sleep quality, media use and book reading with behavioral problems… | Screen Time and Associated Factors in Early Adolescent… | C + E: вопрос из трёх частей; конкурент покрывает только «screen time», зато это слово в названии |
| 13 | arXiv | опустил | 7 → 10 | generating adversarial traffic to test autonomous vehicles | A Modeled Approach for Online Adversarial Test of Operational Vehicle Safety | LLM-attacker: Adversarial Scenario Generation for Autonomous Driving… | C (+A): правильная написана жаргоном (POV, SV), конкурент — тоже генерация опасных сценариев |
| 26 | arXiv | опустил | 7 → 9 | reinforcement learning competition for citywide signal control | DQN Control Solution for KDD Cup 2021 City Brain Challenge | Reinforcement Learning for Traffic Signal Control… | E: в правильной «DQN» и «KDD Cup» вместо «reinforcement learning», у конкурента слова вопроса прямо в названии |
| 23 | arXiv | опустил | 1 → 4 | reducing communication cost in distributed neural network training | CD-SGD: Distributed SGD with Compression… | FedCau: … Communication Efficient Federated Learning | D (+A): обе статьи не о транспорте (traffic = сетевой трафик) и обе по теме вопроса |
| 6 | arXiv | не найдена | 22 | choosing features from brain and muscle signals for grasp classification | Feature selection for gesture recognition in IoT for healthcare | Sleep Apnea Detection… Multiple Bio-Signals (PubMed) | D + C: статья не о транспорте, «brain and muscle» глубоко в аннотации; редкий случай, когда наверху статья из другого источника |

## Выводы
1. Около трети разобранных ошибок (7 из 18) — не настоящие ошибки: на короткий вопрос отвечают
   несколько статей, а засчитывается одна. Реальное качество выше измеренного (метрика — оценка снизу).
2. Главная настоящая причина — разные слова: бытовой вопрос против научного термина. Поиск
   по словам (BM25) такое не находит, а реранкер не всегда знает синонимы (teeth grinding = bruxism).
3. Реранкер сильно опирается на буквальные совпадения слов вопроса с названием статьи
   (подтверждает интерпретация: слова, которые есть в статье, дают в среднем 2,88 к оценке, слова,
   которых в статье нет, — 0,65).
4. Шум корпуса arXiv (не транспортные статьи со словом «traffic») даёт часть ошибок.
5. Русские вопросы: nDCG@10 0,271 против 0,850, BM25 не работает (0,010), реранкер обучен
   только на английском и ухудшает результат dense-поиска (0,532 → 0,271).

## Что можно улучшить
- Переводить русский вопрос на английский перед поиском (той же LLM).
- Расширять запрос синонимами и терминами (query expansion) — помогает категории B.
- Учитывать несколько правильных статей в разметке (оценка, похожая на реальную).
- Дообучать реранкер на парах с разной лексикой вопроса и статьи; больше эпох и данных для arXiv.
- Очистить корпус arXiv от статей про сетевой трафик.
