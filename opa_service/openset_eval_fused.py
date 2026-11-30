"""Open-set evaluation on the DEPLOYED configuration (fused three-trunk embedding).

The earlier leave-one-tool-out numbers were measured with a single-trunk embedding. Since
the service now embeds through the localiser plus both detectors and concatenates the
per-trunk whitened vectors, the rejection thresholds and the coverage/accuracy trade-off
have to be re-measured in that space; otherwise the paper would quote a number the
deployed system does not reproduce.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import OpaEngine, l2n   # noqa: E402

KSET = Path(r"E:\datasets\kshot_tools")
EXTS = (".png", ".jpg", ".jpeg", ".webp")


def files(p: Path):
    return [q for q in sorted(p.rglob("*")) if q.suffix.lower() in EXTS]


def signals(Q, P):
    S = Q @ P.T
    srt = np.sort(S, axis=1)
    top1 = srt[:, -1]
    margin = srt[:, -1] - srt[:, -2]
    z = (top1 - S.mean(1)) / (S.std(1) + 1e-9)
    return top1, margin, z


def fit_thresholds(samples, protos, X_ref):
    known = []
    for t, S in samples.items():
        if len(S) < 3:
            continue
        for j in range(len(S)):
            rest = np.delete(S, j, axis=0)
            proto = l2n(rest.mean(0))
            sims = rest @ proto
            srt = np.sort(sims)
            known.append([srt[-1], srt[-1] - srt[-2],
                          (srt[-1] - sims.mean()) / (sims.std() + 1e-9)])
    known = np.asarray(known, np.float32)
    P = np.stack([protos[t] for t in samples])
    u1, um, uz = signals(X_ref, P)
    unk = np.stack([u1, um, uz], 1)
    ths = []
    for c in range(3):
        best, bt = -1.0, float(np.percentile(known[:, c], 5))
        for th in np.unique(np.concatenate([known[:, c], unk[:, c]])):
            tpr = float((known[:, c] >= th).mean())
            fpr = float((unk[:, c] >= th).mean())
            if tpr - fpr > best:
                best, bt = tpr - fpr, float(th)
        ths.append(bt)
    return ths


def main():
    eng = OpaEngine()
    tools = sorted(p.name for p in (KSET / "tools").iterdir() if p.is_dir())
    reals = files(KSET / "real")
    print(f"tools={len(tools)} reals={len(reals)}", flush=True)
    n = eng._fit_trunk_whitens(reals)
    print(f"whitening fitted per trunk on {n} real images: {list(eng._whitens)}", flush=True)

    sup = {t: eng._fused(files(KSET / "tools" / t / "support")) for t in tools}
    qry = {t: eng._fused(files(KSET / "tools" / t / "query")) for t in tools}
    X_ref = eng._fused(reals)
    print("embeddings ready", flush=True)

    rules = ("top1", "margin", "z", "all3")
    R = {r: {"rej": [], "acc": [], "corr": []} for r in rules}
    for held in tools:
        keep = [t for t in tools if t != held]
        samples = {t: sup[t] for t in keep}
        protos = {t: l2n(sup[t].mean(0)) for t in keep}
        t1, tm, tz = fit_thresholds(samples, protos, X_ref)
        P = np.stack([protos[t] for t in keep])

        for rule in rules:
            def accept(top1, margin, z, rule=rule):
                if rule == "top1":
                    return top1 >= t1
                if rule == "margin":
                    return margin >= tm
                if rule == "z":
                    return z >= tz
                return (top1 >= t1) & (margin >= tm) & (z >= tz)

            q1, qm, qz = signals(qry[held], P)
            R[rule]["rej"].append(float((~accept(q1, qm, qz)).mean()))
            na = nt = okc = 0
            for i, t in enumerate(keep):
                c1, cm, cz = signals(qry[t], P)
                pred = (qry[t] @ P.T).argmax(1)
                m = accept(c1, cm, cz)
                na += int(m.sum()); nt += len(m)
                okc += int(((pred == i) & m).sum())
            R[rule]["acc"].append(na / max(1, nt))
            R[rule]["corr"].append(okc / max(1, na))

    print("\n=== 开集归因（部署配置：三主干融合嵌入，25 折留一工具）===")
    print(f"{'规则':<8}{'未知拒识':>10}{'已知接受':>10}{'接受后准确':>12}")
    for rule in rules:
        print(f"{rule:<8}{np.mean(R[rule]['rej']):>10.3f}{np.mean(R[rule]['acc']):>10.3f}"
              f"{np.mean(R[rule]['corr']):>12.3f}")


if __name__ == "__main__":
    main()
