"""Generate the shipped default reference distribution (real images only).

The detector's raw sigmoid is badly calibrated: on Celeb-DF real frames the median score is
0.86, so a naive 0.5 threshold would call half of all genuine photos fake. Instead of a free
parameter, we ship the empirical distribution of the ensemble score on REAL images and
report a percentile, i.e. "this image scores higher than X% of genuine images".

This is the real-only operating point in practice: the reference needs no forgeries and no
labels, and the platform lets a user replace it with real images from their own domain
(POST /calibrate) which is exactly the zero-label recalibration we report in the paper.

    python opa_service/make_calibration.py --n 1200
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from engine import OpaEngine   # noqa: E402

IDX = Path(r"E:\sysu-exchange\Projects\OPA\features\index_full.csv")
FF = Path(r"D:\ffpp_frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--source", default="FF++ 真实帧（训练同域）")
    ap.add_argument("--out", default=str(Path(__file__).with_name("calibration.json")))
    a = ap.parse_args()

    reals = [str(p) for p in sorted(FF.rglob("*"))
             if p.suffix.lower() in (".png", ".jpg")
             and p.parent.parent.name == "original"]
    rng = random.Random(0)
    rng.shuffle(reals)
    reals = reals[: a.n]
    if not reals:
        raise SystemExit("没有找到 FF++ 真实帧")

    eng = OpaEngine()
    if not eng.dets:
        raise SystemExit("检测权重未加载，无法生成标定")
    from PIL import Image
    scores = []
    for i, p in enumerate(reals):
        try:
            with Image.open(p) as im:
                s = eng._det_scores(im.convert("RGB"))
        except Exception:
            continue
        scores.append(float(np.mean(list(s.values()))))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(reals)}", flush=True)
    scores.sort()
    payload = {"source": a.source, "n": len(scores),
               "quantiles": {f"p{q}": float(np.percentile(scores, q))
                             for q in (50, 75, 90, 95, 99)},
               "scores": [round(s, 6) for s in scores]}
    Path(a.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"written {a.out}  n={len(scores)}  "
          f"p50={np.percentile(scores,50):.3f} p95={np.percentile(scores,95):.3f}")


if __name__ == "__main__":
    main()
