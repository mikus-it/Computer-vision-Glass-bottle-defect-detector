"""Apstrādes laika un caurlaidspējas mērījumi (1.10. un 1.11. formula).

Lietošana:
    python tools/benchmark.py --data data/test --threads 1 2 --stream 600
"""

from __future__ import annotations

import argparse
import platform
import tempfile
import time

import numpy as np
from common import save

from inspector import config
from inspector.outputs import Journal, RejectSimulator
from inspector.pipeline import Inspector
from inspector.source import PairSource


def stats(v) -> dict:
    v = np.asarray(v)
    return dict(
        mean=v.mean(),
        median=np.median(v),
        p95=np.percentile(v, 95),
        p99=np.percentile(v, 99),
        max=v.max(),
        min=v.min(),
    )


def cpu_name() -> str:
    try:
        return next(
            x.split(":", 1)[1].strip()
            for x in open("/proc/cpuinfo")
            if x.startswith("model name")
        )
    except (OSError, StopIteration):
        return platform.processor()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/test")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument(
        "--stream", type=int, default=0, help="pudeļu skaits plūsmas simulācijā"
    )
    ap.add_argument("--rates", type=float, nargs="+", default=[14000 / 3600])
    ap.add_argument("--out", default="results/benchmark.json")
    a = ap.parse_args()
    import os

    out = dict(
        cpu=cpu_name(),
        cores=os.cpu_count(),
        system=platform.platform(),
        python=platform.python_version(),
        single={},
        stream=[],
    )
    with tempfile.TemporaryDirectory() as tmp:
        for th in a.threads:
            ins, source = Inspector(
                config.load(a.config, models__threads=th)
            ), PairSource(a.data)
            journal, rejects = Journal(tmp), RejectSimulator(tmp)

            def after(r):
                journal.write(r)
                rejects.trigger(r)

            # iesildīšana: pirmo piecu pudeļu laiku neskaita
            for _, pair in zip(range(5), source):
                ins.inspect(pair, after)
            t = {k: [] for k in ("ieg", "prieks", "prog", "pec", "kop")}
            for _, pair in zip(range(a.n), source):
                r = ins.inspect(pair, after)
                for k, v in r.times.items():
                    t[k].append(v)
                t["kop"].append(r.total_ms)
            out["single"][th] = {k: stats(v) for k, v in t.items()} | {
                "n": len(t["kop"]),
                "values": t["kop"],
            }
            s = out["single"][th]
            print(
                f"{th} pavedieni: "
                + "  ".join(f"T{k} {s[k]['mean']:.1f}" for k in t)
                + f"  p95 {s['kop']['p95']:.1f}  max {s['kop']['max']:.1f} ms"
            )
            if a.stream and th == max(a.threads):
                for rate in a.rates:
                    lat, busy, start = [], 0.0, time.perf_counter()
                    for pair in source.feed(rate, a.stream):
                        r = ins.inspect(pair, after)
                        done = time.perf_counter()
                        lat.append((done - pair.due) * 1000)
                        busy += r.total_ms / 1000
                    span, tact = time.perf_counter() - start, 1000 / rate
                    late = int((np.array(lat) > tact).sum())
                    out["stream"].append(
                        dict(
                            rate=rate,
                            n=a.stream,
                            seconds=span,
                            throughput=a.stream / span,
                            tact_ms=tact,
                            late=late,
                            load=busy / span,
                            latency=stats(lat),
                            values=lat,
                        )
                    )
                    print(
                        f"plūsma {rate:.2f} pud./s: {a.stream} pudeles {span:.1f} s, faktiski {a.stream / span:.2f} pud./s, "
                        f"aizkave vid. {np.mean(lat):.0f} ms, maks. {np.max(lat):.0f} ms, pārsniedz takti {late}, noslodze {busy / span:.0%}"
                    )
            journal.close()
    save(a.out, out)


if __name__ == "__main__":
    main()
