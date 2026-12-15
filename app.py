"""Local web chat for the RAG pipeline.  Run: python app.py  ->  http://127.0.0.1:8000"""
import json, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import rag

PORT = int(os.getenv("PORT", "8000"))
ALLOWED_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
FILES = {"/": (rag.ROOT / "static" / "index.html", "text/html; charset=utf-8"),
         "/decision.pdf": (rag.PDF, "application/pdf")}
lock = threading.Lock()          # one model inference at a time
retriever = None


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        entry = FILES.get(self.path.split("?")[0])   # fixed allow-list: .env can never be served
        if self.headers.get("Host") not in ALLOWED_HOSTS or not entry:
            return self.send(404, {"error": "not found"})
        self.send(200, entry[0].read_bytes(), entry[1])

    def do_POST(self):
        if (self.path != "/api/ask" or self.headers.get("Host") not in ALLOWED_HOSTS
                or not self.headers.get("Content-Type", "").startswith("application/json")):
            return self.send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 4096:
                raise ValueError
            q = json.loads(self.rfile.read(n))["question"].strip()
            if not q:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.send(400, {"error": "Send a question (under 4 KB)."})
        try:
            with lock:
                text, hits = rag.answer(q, retriever)
        except Exception as e:
            print("error:", type(e).__name__)
            return self.send(500, {"error": "Something went wrong - see the server terminal."})
        self.send(200, {"answer": text, "sources": [
            {"n": i + 1, "page": h["page"], "cite": rag.cite(h), "section": h["section"], "text": h["text"]}
            for i, h in enumerate(hits)]})


if __name__ == "__main__":
    print("Loading index and models...")
    retriever = rag.Retriever()
    print(f"Open http://127.0.0.1:{PORT}   (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
