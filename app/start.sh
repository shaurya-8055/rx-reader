#!/bin/sh
# Start llama-server, wait until it is healthy, then run the demo UI. Fail loudly if the server dies.
/app/llama-server -hf shaurya-8055/rx-reader-2b:Q4_K_M --host 127.0.0.1 --port 8080 -c 4096 &
pid=$!
for _ in $(seq 1 600); do  # up to 10 min: first start downloads the weights
  kill -0 "$pid" 2>/dev/null || { echo "llama-server exited" >&2; exit 1; }
  python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/health', timeout=2)" 2>/dev/null && exec python app/app.py
  sleep 1
done
echo "llama-server not healthy after 600s" >&2
exit 1
