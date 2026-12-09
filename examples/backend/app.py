import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import rag
UI = Path(__file__).parent.parent / "frontend" / "index.html"

class Handler(BaseHTTPRequestHandler):
    def send(self, code, data, kind="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, UI.read_bytes(), "text/html")
        if self.path == "/api/documents":
            rows = rag.connect().execute("SELECT d.name,COUNT(c.id) FROM documents d LEFT JOIN chunks c ON c.doc_id=d.id GROUP BY d.id").fetchall()
            return self.send(200, [{"name": n, "chunks": c} for n, c in rows])
        self.send(404, {"error": "not found"})

    def do_POST(self):
        try:
            if "application/json" not in self.headers.get("Content-Type", ""):
                raise ValueError("send application/json")
            size = int(self.headers.get("Content-Length", 0))
            if size > 1_000_000:
                raise ValueError("request too large")
            data = json.loads(self.rfile.read(size))
            if self.path == "/api/documents":
                return self.send(201, {"chunks": rag.ingest(rag.connect(), data["name"], data["text"])})
            if self.path == "/api/ask":
                return self.send(200, rag.answer(rag.connect(), data["question"], data.get("strategy", "hybrid")))
            self.send(404, {"error": "not found"})
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            self.send(400, {"error": f"invalid request: {e}"})
        except OSError as e:
            self.send(503, {"error": f"model service unavailable: {e}"})

if __name__ == "__main__":
    print("http://localhost:8000")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
