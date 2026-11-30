"""Open-set evaluation: can the system say "I don't know this tool"?

Attribution is closed-world by construction as soon as you always pick the nearest
prototype, which is exactly the failure mode visible in the UI. This script measures the
open-set behaviour properly, with leave-one-tool-out folds:

  * register 24 tools, then present queries from the 25th tool, which is NOT registered;
  * a good system rejects them (unknown-tool rejection rate);
  * queries from the registered tools should be accepted, and when accepted, correct.

The rejection threshold is fitted exactly as the service does it, with no labels:
Youden point between the leave-one-out similarities of the support sets and the
similarities of real images (which belong to no tool at all).

Embeddings are computed once per tool and reused across folds, so the whole sweep is
cheap.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import GRID, OpaEngine, l2n   # noqa: E402,F401

KSET = Path(r"E:\datasets\kshot_tools")
TOOL_IMG = (".png", ".jpg", ".jpeg", ".webp")


def files(path: Path) -> list[Path]:
    return [q for q in sorted(path.rglob("*")) if q.suffix.lower() in TOOL_IMG]


def _scores(Q, P):
    S = Q @ P.T
    srt = np.sort(S, axis=1)
    top1 = srt[:, -1]
    margin = srt[:, -1] - srt[:, -2] if S.shape[1] > 1 else np.zeros(len(S))
    mu = S.mean(1)
    sd = S.std(1) + 1e-9
    z = (top1 - mu) / sd
    return S, top1, margin, z


def fit_multi(samples: dict, X_ref: np.ndarray):
    protos = np.stack([l2n(S.mean(0)) for S in samples.values()])
    known = []
    for t, S in samples.items():
        if len(S) < 3:
            continue
        for j in range(len(S)):
            rest = np.delete(S, j, axis=0)
            proto = l2n(rest.mean(0))
            others = [l2n(np.delete(S, j, axis=0).mean(0))]
            sims = S[j] @ protos.T
            srt = np.sort(sims)
            known.append((float(srt[-1]), float(srt[-1] - srt[-2]),
                          float((srt[-1] - sims.mean()) / (sims.std() + 1e-9))))
    known = np.asarray(known, np.float32)
    _, top1, margin, z = _scores(X_ref, protos)
    unk = np.stack([top1, margin, z], 1)
    thr = []
    for c in range(3):
        best, best_t = -1.0, float(np.percentile(known[:, c], 5))
        for th in np.unique(np.concatenate([known[:, c], unk[:, c]])):
            tpr = float((known[:, c] >= th).mean())
            fpr = float((unk[:, c] >= th).mean())
            if tpr - fpr > best:
                best, best_t = tpr - fpr, float(th)
        thr.append(best_t)
    return thr


def fit_threshold(samples: dict, X_ref: np.ndarray):
    """same rule as engine._fit_reject_threshold, kept here so the sweep does not
    depend on a live gallery registration"""
    known = []
    for t, S in samples.items():
        if len(S) < 3:
            continue
        for j in range(len(S)):
            rest = np.delete(S, j, axis=0)
            proto = l2n(rest.mean(0))
            known.append(float(np.dot(S[j], proto)))
    known = np.asarray(known, np.float32)
    protos = np.stack([l2n(S.mean(0)) for S in samples.values()])
    unknown = (X_ref @ protos.T).max(1) if len(X_ref) else np.array([], np.float32)
    best, thr = -1.0, float(np.percentile(known, 5))
    for th in np.unique(np.concatenate([known, unknown])):
        tpr = float((known >= th).mean())
        fpr = float((unknown >= th).mean())
        if tpr - fpr > best:
            best, thr = tpr - fpr, float(th)
    return thr, known, unknown


def main():
    eng = OpaEngine()
    tools = sorted(p.name for p in (KSET / "tools").iterdir() if p.is_dir())
    print(f"tools = {len(tools)}")

    raw_sup = {t: eng._embed_paths(files(KSET / "tools" / t / "support")) for t in tools}
    raw_qry = {t: eng._embed_paths(files(KSET / "tools" / t / "query")) for t in tools}
    raw_real = eng._embed_paths(files(KSET / "real"))
    print(f"embeddings ready: sup {raw_sup[tools[0]].shape} "
          f"real {raw_real.shape}")

    # one whitening, fitted on real images only (as the service does)
    from sklearn.covariance import ledoit_wolf
    mu = raw_real.mean(0, keepdims=True)
    C, _ = ledoit_wolf(raw_real, assume_centered=False)
    w, V = np.linalg.eigh(C)
    M = V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-8))) @ V.T
    W = lambda Z: np.stack([l2n((z - mu.reshape(-1)) @ M) for z in Z])   # noqa: E731
    sup = {t: W(raw_sup[t]) for t in tools}
    qry = {t: W(raw_qry[t]) for t in tools}
    real = W(raw_real)

    rules = ["top1", "margin", "zscore", "top1&margin", "all3"]
    R = {r: {"rej": [], "acc": [], "corr": []} for r in rules}
    print("\nfold  " + "  ".join(f"{r}(rej/acc/corr)" for r in rules))
    for held in tools:
        keep = [t for t in tools if t != held]
        samples = {t: sup[t] for t in keep}
        t1, tm, tz = fit_multi(samples, real)
        protos = {t: l2n(sup[t].mean(0)) for t in keep}
        P = np.stack([protos[t] for t in keep])
        row = []
        for rule in rules:
            _, top1h, mh, zh = _scores(qry[held], P)
            def ok(top1, margin, z):
                if rule == "top1":
                    return top1 >= t1
                if rule == "margin":
                    return margin >= tm
                if rule == "zscore":
                    return z >= tz
                if rule == "top1&margin":
                    return (top1 >= t1) & (margin >= tm)
                return (top1 >= t1) & (margin >= tm) & (z >= tz)
            rej = float((~ok(top1h, mh, zh)).mean())
            n_a = n_t = ok_c = 0
            for i, t in enumerate(keep):
                _, top1, margin, z = _scores(qry[t], P)
                pred = (qry[t] @ P.T).argmax(1)
                m = ok(top1, margin, z)
                n_a += int(m.sum()); n_t += len(m)
                ok_c += int(((pred == i) & m).sum())
            R[rule]["rej"].append(rej)
            R[rule]["acc"].append(n_a / max(1, n_t))
            R[rule]["corr"].append(ok_c / max(1, n_a))
            row.append(f"{rej:.2f}/{n_a / max(1, n_t):.2f}/{ok_c / max(1, n_a):.2f}")
        print(f"{held:20s} " + "  ".join(row))

    print("\n=== 开集归因汇总（25 折留一工具） ===")
    print(f"{'规则':<12}{'未知拒识率':>12}{'已知接受率':>12}{'接受后准确率':>14}")
    for rule in rules:
        print(f"{rule:<12}{np.mean(R[rule]['rej']):>12.3f}{np.mean(R[rule]['acc']):>12.3f}"
              f"{np.mean(R[rule]['corr']):>14.3f}")


if __name__ == "__main__":
    main()
