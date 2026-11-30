#!/usr/bin/env python3
"""Records a coding-agent session as a replayable request file (requests/agent_session.json).

1. proxy: put this between the agent and a server; every chat request and its usage is appended to LOG.
     record_session.py proxy UPSTREAM_URL PORT LOG.jsonl
2. build: turn the log into the request file. Each turn's messages must extend the previous turn's (no
   compaction; the session ends at the first turn that does not); the file keeps the last message list once plus, per turn, how many messages it sent and how
   many tokens the model generated. Paths and names given with --replace are rewritten everywhere.
     record_session.py build LOG.jsonl OUT.json [--replace OLD=NEW ...]

How agent_session.json was recorded is in README.md."""

import http.server
import json
import socketserver
import sys
import threading
import urllib.error
import urllib.request


def proxy(upstream, port, log_path):
    lock = threading.Lock()

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def forward(self, method):
            n = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(n) if n else None
            req = urllib.request.Request(
                upstream + self.path,
                data=data,
                method=method,
                headers={"Content-Type": self.headers.get("Content-Type", "application/json")},
            )
            usage = None
            try:
                r = urllib.request.urlopen(req, timeout=3600)
                status = r.status
            except urllib.error.HTTPError as e:
                r, status = e, e.code
            self.send_response(status)
            for k, v in r.headers.items():
                if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for line in r:
                if line.startswith(b"data:") and b'"usage"' in line:
                    try:
                        usage = json.loads(line[5:]).get("usage") or usage
                    except ValueError:
                        pass
                elif line.startswith(b"{") and b'"usage"' in line:
                    try:
                        usage = json.loads(line).get("usage") or usage
                    except ValueError:
                        pass
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            if method == "POST" and self.path.endswith("/chat/completions") and data:
                with lock, open(log_path, "a") as f:
                    f.write(
                        json.dumps({"status": status, "usage": usage, "request": json.loads(data)}, ensure_ascii=False)
                        + "\n"
                    )

        def do_GET(self):
            self.forward("GET")

        def do_POST(self):
            self.forward("POST")

    class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    S(("127.0.0.1", port), H).serve_forever()


def build(log_path, out_path, replace):
    rows = [json.loads(line) for line in open(log_path) if line.strip()]
    rows = [r for r in rows if r["status"] == 200 and r["usage"]]
    text = json.dumps(rows, ensure_ascii=False)
    for old, new in replace:
        text = text.replace(old, new)
    rows = json.loads(text)
    msgs, turns = [], []
    for r in rows:
        m = r["request"]["messages"]
        if m[: len(msgs)] != msgs or len(m) < len(msgs):
            print(f"turn {len(turns)} does not extend the previous one (compaction?): the session ends there")
            rows = rows[: len(turns)]
            break
        msgs = m
        turns.append({"messages": len(m), "max_tokens": max(16, r["usage"]["completion_tokens"])})
    if not turns:
        sys.exit(f"{log_path}: no successful request to build a session from")
    first = rows[0]["request"]
    params = {
        k: v
        for k, v in first.items()
        if k not in ("messages", "model", "max_tokens", "max_completion_tokens", "stream", "stream_options")
    }
    params["temperature"] = 0
    out = {"params": params, "messages": msgs, "turns": turns}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
    ctx = [r["usage"]["prompt_tokens"] for r in rows]
    print(
        f"{len(turns)} turns, prompt {ctx[0]}..{ctx[-1]} tokens, {sum(t['max_tokens'] for t in turns)} generated tokens"
    )


if __name__ == "__main__":
    if sys.argv[1] == "proxy":
        proxy(sys.argv[2].rstrip("/"), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "build":
        rep = [a.split("=", 1) for a in sys.argv[4:] if a != "--replace"]
        build(sys.argv[2], sys.argv[3], rep)
    else:
        sys.exit(__doc__)
