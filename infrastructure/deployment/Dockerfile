FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ASTRAEA_ENV=production

COPY pyproject.toml README.md ./
COPY astraea ./astraea
COPY backend ./backend
COPY data ./data
COPY knowledge ./knowledge
COPY models ./models
COPY simulation ./simulation
COPY research ./research
COPY infrastructure ./infrastructure
COPY governance ./governance
COPY apps ./apps

RUN pip install --no-cache-dir -e ".[api,data,ml,fraud,credit]"

EXPOSE 8000
CMD ["uvicorn", "backend.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
