"""End-to-end check of the sidecar: analyse a real and a fake, then recalibrate."""
from __future__ import annotations

import base64
import csv
import json
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:3210"
CELEB = Path(r"D:\celebdf_frames\index.csv")


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode())


def get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read().decode())


def show(tag: str, path: str) -> None:
    raw = Path(path).read_bytes()
    out = post("/analyze", {"image": base64.b64encode(raw).decode(), "name": tag})
    d = out["detection"]
    ev = out.get("evidence", {})
    pct = d.get("percentile")
    print(f"  {tag:5s} ens={d['ensemble']:.3f}  pct={pct:6.1f}  flag={d['flagged']}  "
          f"ref={d.get('reference')}  top={ev.get('top1')} {ev.get('top1_score'):.3f}")


def main():
    h = get("/health")
    print("health: calibration =", h.get("calibration"))
    rows = list(csv.DictReader(open(CELEB)))
    reals = [r["path"] for r in rows if r["label"] == "real"]
    fakes = [r["path"] for r in rows if r["label"] == "fake"]

    print("\n[1] 默认参考（FF++ 真实帧，训练同域）")
    show("real", reals[7])
    show("fake", fakes[7])

    print("\n[2] 用 60 张 Celeb 真实帧重新标定（零标签、零伪造）")
    cal = post("/calibrate", {"dir": str(Path(reals[0]).parent)})
    print("   calibrate ->", cal)
    show("real", reals[8])
    show("fake", fakes[8])


if __name__ == "__main__":
    main()
