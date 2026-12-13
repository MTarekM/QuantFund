FROM python:3.11-slim

ARG QUANTFUND_CODE_VERSION=unknown
ENV QUANTFUND_CODE_VERSION=${QUANTFUND_CODE_VERSION}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN groupadd --system --gid 10001 quantfund \
    && useradd --system --uid 10001 --gid quantfund --home-dir /app quantfund

COPY pyproject.toml README.md ./
COPY backend ./backend
COPY web ./web

RUN pip install --no-cache-dir . \
    && mkdir -p /data \
    && chown -R quantfund:quantfund /app /data

USER quantfund

EXPOSE 8000

CMD ["uvicorn", "quantfund.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
