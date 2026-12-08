# fraudkernel scoring service. Build from the repository root: docker build -f deploy/Dockerfile -t fraudkernel-serve:local .
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime, which the slim image leaves out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install ".[serve,ml]"

# Run as a normal user; /data holds the alert database and the decision log.
RUN useradd --system --uid 10001 --no-create-home fraudkernel \
    && mkdir /data \
    && chown fraudkernel /data
USER fraudkernel
VOLUME /data
EXPOSE 8000

# The demo model is fitted at start-up, so give it time before the first check counts.
HEALTHCHECK --interval=15s --timeout=3s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"]

# The API key comes from the environment (FRAUDKERNEL_API_KEY); the service refuses to start without one.
CMD ["fraudkernel", "serve", "--host", "0.0.0.0", "--db", "/data/alerts.db", "--log", "/data/decisions.jsonl"]
