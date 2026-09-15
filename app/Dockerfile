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
# llama-server downloads the Q4_K_M GGUF and its mmproj from the Hub (public repo); then the demo UI
ENTRYPOINT []
CMD ["sh", "-c", "llama-server -hf shaurya-8055/rx-reader-2b:Q4_K_M --host 127.0.0.1 --port 8080 -c 4096 & exec python app/app.py"]
