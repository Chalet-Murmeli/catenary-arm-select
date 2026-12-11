FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    CATENARY_LEDGER_DB=/tmp/catenary_arm_select.db \
    CATENARY_HTTP_HOST=0.0.0.0 \
    CATENARY_HTTP_PORT=18491

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY docs ./docs
COPY src ./src
COPY tests ./tests

EXPOSE 18491

CMD ["python3", "-m", "catenary_arm_select.cli", "serve", "--host", "0.0.0.0", "--port", "18491"]
