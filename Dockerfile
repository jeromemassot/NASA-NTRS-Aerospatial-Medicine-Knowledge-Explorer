FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv

COPY pyproject.toml ./
RUN uv pip install --system --no-cache -r pyproject.toml

COPY Tools ./Tools
COPY Agents ./Agents
COPY ["Explorer UI", "./Explorer UI"]
COPY landing ./landing
COPY ["Knowledge Base/NASA/csv/space-medicine-ntrs-pdf-urls.csv", "./Knowledge Base/NASA/csv/"]
COPY ["Knowledge Base/NASA/csv/external-documents-pdf-urls.csv", "./Knowledge Base/NASA/csv/"]

RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn api:app --app-dir 'Explorer UI' --host 0.0.0.0 --port ${PORT:-8080}"]
