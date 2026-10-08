import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from PIL import Image

from rxreader.extract.llamacpp import extract_llamacpp
from rxreader.extract.local import MAX_SIDE
from rxreader.extract.prompt import PAGE_INSTRUCTION, SYSTEM_PROMPT

CONTENT = '{"lines":[{"drug":"Dolo","strength":"650"}]}'


def _serve(seen):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            toks = ['{"lines":[{"drug":"', "Dolo", '","strength":"650"}]}']
            resp = {"choices": [{
                "message": {"content": CONTENT},
                "logprobs": {"content": [{"token": t, "logprob": -0.1} for t in toks]},
            }]}
            out = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_llamacpp_request_shape(tmp_path):
    img = tmp_path / "p.png"
    Image.new("RGB", (3000, 2000), "white").save(img)
    seen = {}
    srv = _serve(seen)
    try:
        ex = extract_llamacpp(img, url=f"http://127.0.0.1:{srv.server_port}")
    finally:
        srv.shutdown()
    body = seen["body"]
    assert seen["path"] == "/v1/chat/completions"
    assert body["logprobs"] is True and body["temperature"] == 0 and body["max_tokens"] == 512
    system, user = body["messages"]
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    url = user["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as sent:
        assert max(sent.size) == MAX_SIDE  # same thumbnail as the transformers extractor
    assert user["content"][1] == {"type": "text", "text": PAGE_INSTRUCTION}
    assert [l.drug for l in ex.prescription.lines] == ["Dolo"]
    assert ex.line_conf is not None and len(ex.line_conf) == 1 and 0.89 < ex.line_conf[0] < 0.91
    assert ex.cost_usd == 0 and ex.latency_s > 0
