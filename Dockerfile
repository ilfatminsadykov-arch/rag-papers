# Из одного файла собираются два образа:
#   api — FastAPI + модели + данные + векторная база (всё внутри, ничего подключать не нужно)
#   web — интерфейс Streamlit (лёгкий, без моделей)
FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

FROM base AS web
COPY requirements-web.txt .
RUN pip install -r requirements-web.txt
COPY .streamlit/ .streamlit/
COPY web/ web/
EXPOSE 8501
CMD ["streamlit", "run", "web/app.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]

FROM base AS api
# torch только для CPU: версия с CUDA в несколько раз больше
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt
COPY models/ models/
COPY src/search.py src/save_encoder.py src/
# если models/e5 не подготовлена заранее, модель скачается здесь
RUN python src/save_encoder.py
COPY data/ data/
COPY index/ index/
COPY src/ src/
# модели уже внутри, в интернет за ними не ходим
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
