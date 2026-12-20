# Build context is this directory (agents/) — matches `gcloud run deploy --source agents/`.
# Backend API only; the demo UI lives in ../frontend/ as a separate deployable service.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . agents/

ENV PYTHONUNBUFFERED=1
# User queries may contain PHI: store timings/tokens only unless explicitly overridden.
ENV TELEMETRY_CAPTURE_CONTENT=false
EXPOSE 8080

# Cloud Run injects $PORT (default 8080); local `docker run -e PORT=8000 ...` overrides it.
CMD ["sh", "-c", "uvicorn agents.server:app --host 0.0.0.0 --port ${PORT:-8080}"]
