# Build from the repo root: docker build -f app/Dockerfile .
FROM ghcr.io/ggml-org/llama.cpp:server

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv \
    && rm -rf /var/lib/apt/lists/* && python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/srv/src PYTHONUNBUFFERED=1

WORKDIR /srv
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

# the rxreader package is imported from src/ (no build); rules + fixture catalog are the demo defaults
COPY src src
COPY data/rules data/rules
COPY tests/fixtures/catalog.csv tests/fixtures/catalog.csv
COPY app/app.py app/app.py

EXPOSE 7860
# start.sh runs /app/llama-server (downloads the Q4_K_M GGUF + mmproj from the public Hub repo), waits for /health, then the UI
ENV LLAMA_CACHE=/tmp/llama-cache
COPY app/start.sh app/start.sh
ENTRYPOINT []
CMD ["sh", "app/start.sh"]
