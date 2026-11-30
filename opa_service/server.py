"""OPA 侧车 HTTP 服务（标准库实现，零额外依赖）。

    GET  /health                  -> 模型 / 图库状态
    POST /analyze  {image,name}   -> 检测 + 8 部位证据 + 叠加图 + 开集归因
    POST /gallery  {dir,force}    -> 把目录注册成归因图库（每个子目录 = 一个工具）
    POST /calibrate {dir}         -> 用一批真实图重定检测阈值（零标签）
    POST /gallery/reset           -> 清空图库

启动（权重目录通过环境变量指定）：
    $env:OPA_WEIGHTS_DIR = "E:\\sysu-exchange\\Projects\\OPA\\weights"
    E:\\conda\\envs\\pytorch\\python.exe opa_service\\server.py
"""
from __future__ import annotations

import base64
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import OpaEngine  # noqa: E402

MAX_BODY = 64 * 1024 * 1024
ENGINE: OpaEngine | None = None
DEFAULT_PORT = int(os.environ.get("OPA_PORT", "3210"))


class Handler(BaseHTTPRequestHandler):
    server_version = "OpaService/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):      # 只由我们自己打关键日志
        return

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self):                       # noqa: N802
        if self.path.rstrip("/") in ("/health", ""):
            return self._send(200, ENGINE.status())
        return self._send(404, {"error": "not found"})

    def do_POST(self):                      # noqa: N802
        path = self.path.rstrip("/")
        try:
            if path == "/analyze":
                body = self._read_json()
                img = body.get("image") or ""
                if not img:
                    return self._send(400, {"error": "missing image"})
                raw = base64.b64decode(img.split(",")[-1])
                out = ENGINE.analyze(raw)
                out["name"] = body.get("name") or ""
                print(f"[opa] analyze {out['name'] or '(no name)'} "
                      f"det={out.get('detection', {}).get('ensemble')}", flush=True)
                return self._send(200, out)
            if path == "/gallery":
                body = self._read_json()
                d = body.get("dir") or ""
                if not d:
                    return self._send(400, {"error": "missing dir"})
                return self._send(200, ENGINE.register_gallery(d, bool(body.get("force"))))
            if path == "/calibrate":
                body = self._read_json()
                d = body.get("dir") or ""
                if not d:
                    return self._send(400, {"error": "missing dir"})
                out = ENGINE.calibrate(d)
                print(f"[opa] calibrate -> {out}", flush=True)
                return self._send(200, out)
            if path == "/gallery/reset":
                ENGINE.gallery = {}
                ENGINE.gallery_samples = {}
                ENGINE.gallery_meta = {}
                ENGINE.attr_threshold = None
                ENGINE.attr_stats = None
                ENGINE._whiten = None
                ENGINE._whitens = {}
                return self._send(200, {"ok": True})
        except Exception as exc:            # noqa: BLE001
            traceback.print_exc()
            return self._send(500, {"error": str(exc)})
        return self._send(404, {"error": "not found"})


def main() -> None:
    global ENGINE
    print("[opa] loading models ...", flush=True)
    ENGINE = OpaEngine()
    st = ENGINE.status()
    print(f"[opa] device={st['device']} localiser={st['localiser']} "
          f"detectors={st['detectors']}", flush=True)
    if st["notes"]:
        for n in st["notes"]:
            print(f"[opa] note: {n}", flush=True)
    port = DEFAULT_PORT
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[opa] listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
