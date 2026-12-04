"""A local stand-in for a vLLM completions endpoint: scores the requested choice tokens from a hash of the prompt."""
import argparse
import hashlib
import json
import random
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_server(port=0, model="fake-model", delay_s=0.0):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if delay_s:
                time.sleep(delay_s)
            rng = random.Random(hashlib.sha256(json.dumps(body["prompt"]).encode()).hexdigest())
            tokens = body["logprob_token_ids"]
            scores = {f"token_id:{t}": rng.uniform(-6.0, -0.5) for t in tokens}
            best = max(tokens, key=lambda t: scores[f"token_id:{t}"])
            payload = json.dumps({"model": model, "choices": [{"prompt_token_ids": body["prompt"], "token_ids": [best], "logprobs": {"top_logprobs": [scores]}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            server.requests += 1

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.requests = 0
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default="fake-model")
    parser.add_argument("--delay-ms", type=float, default=0.0)
    args = parser.parse_args()
    make_server(args.port, args.model, args.delay_ms / 1000).serve_forever()
