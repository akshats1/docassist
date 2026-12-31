# DocAssist backend: FastAPI + LangChain + Chroma + fastembed.
# Build: docker build -t docassist-backend backend/
# Secrets (GOOGLE_API_KEY) are passed at run time via env vars; never copied into the image.

# 1. Slim Debian + Python 3.11 (~130 MB instead of ~1 GB for the full image)
FROM python:3.11-slim

# 2. No .pyc files; logs go straight to `docker logs` (no buffering)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. Same layout as the repo, so config.py's REPO_ROOT resolves to /app and data goes to /app/data
WORKDIR /app/backend

# 4. Dependencies first: this slow layer is reused until requirements.txt changes
COPY requirements.txt requirements-providers.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --upgrade "setuptools>=84.1.0"  # base image ships an old one (pip-audit)
# Optional Anthropic/OpenAI support (~89 MB): docker build --build-arg EXTRA_PROVIDERS=true backend/
ARG EXTRA_PROVIDERS=false
RUN if [ "$EXTRA_PROVIDERS" = "true" ]; then pip install --no-cache-dir -r requirements-providers.txt; fi

# 5. Run as a non-root user that owns the data volume and the model folder
RUN useradd --create-home appuser \
    && mkdir -p /app/data /app/models \
    && chown appuser /app/data /app/models
USER appuser

# 6. Bake the embedding model (65 MB) into the image: no Hugging Face download at runtime
ENV FASTEMBED_CACHE_DIR=/app/models
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/models')" \
    && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder as R; R('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/app/models')"

# 7. App code last: changes most often, so only this cheap layer rebuilds on code edits
COPY --chown=appuser app ./app

# 8. Listen on all interfaces so other containers / the host can reach it; one worker (Chroma is
#    a local on-disk DB, and the t3.small has 2 GB RAM). No --reload in production.
#    --forwarded-allow-ips: trust X-Forwarded-For only from the Docker network (nginx), so request.client is the
#    real visitor (for rate limits and logs) and a visitor can't fake it. --no-access-log: the app logs JSON itself.
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--forwarded-allow-ips", "172.16.0.0/12", "--no-access-log"]
