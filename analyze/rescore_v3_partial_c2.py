#!/usr/bin/env python3
"""C2 Batch 캐시만으로 판정본을 만든다 (12-08 — Anthropic 크레딧 소진으로 근거 문장 재시도 요청을 보낼 수 없을 때). 새 호출 없음.

    python analyze/rescore_v3_partial_c2.py --set final --runs fin_o1_r1,fin_o2_r1

analyze/rescore_v3_partial.py(판정 B용)와 같은 방식이다. 캐시(results/v2/grade_v3_cache_anthropic_batch.jsonl)에 없는 재시도가 필요한 요점은
  grade_v3_<run>_C2_v3p3.json    — '미확정'(요약 지표에서는 일치가 아닌 것으로 셈, 하한)
  grade_v3_<run>_C2_v3p3_hi.json — '일치'(상한)
으로 두고, 요점마다 pending: true와 첫 판정(first_verdict)을 남긴다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "analyze")]
import grade_v3 as G  # noqa: E402

OUT = ROOT / "results" / "v2"


class Pending(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["dev", "final", "cases"])
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    G.CACHE = OUT / "grade_v3_cache_anthropic_batch.jsonl"
    G._cache = None
    G._load_cache()

    def ask(w, prefix, suffix, run, extra_key=""):  # judge_batch_anthropic.ask와 같은 키, 캐시에 없으면 Pending
        key = hashlib.sha1(f"{G.PROMPT_VERSION}|{G.MODELS[w]}|{G.CFG_NAME[w]}|run{run}|{extra_key}|{prefix}{suffix}".encode()).hexdigest()
        c = G._load_cache()
        if key in c:
            return {**c[key], "cached_hit": True}
        raise Pending()

    def no_realtime(*_a, **_k):
        raise RuntimeError("실시간 호출 금지")
    G.ask = ask
    G._anthropic_json = no_realtime
    import rescore_v3 as RS
    orig = G.judge_point
    for mode, suffix in (("미확정", "_v3p3"), ("일치", "_v3p3_hi")):
        def judge_point(which, prefix, answer, p, run=1, _mode=mode):
            try:
                return orig(which, prefix, answer, p, run)
            except Pending:
                first = ask(which, prefix, G.SUFFIX.format(ptype=p["유형"], sentence=p["요점 문장"], note=f"\n[판정 메모] {p['판정 메모']}" if p.get("판정 메모") else ""), run)["data"]
                return {"verdict": _mode, "evidence": "", "reason": "근거 문장 재시도 미실행(Anthropic 크레딧 소진) — 미확정", "retries": 0, "version": "",
                        "pending": True, "first_verdict": str(first.get("verdict", ""))}
        G.judge_point = judge_point
        sys.argv = ["rescore_v3.py", "--set", a.set, "--runs", a.runs, "--models", "C2", "--suffix", suffix]
        RS.main()
    for t in a.runs.split(","):
        for suffix in ("_v3p3", "_v3p3_hi"):
            path = OUT / f"grade_v3_{t}_C2{suffix}.json"
            d = json.loads(path.read_text(encoding="utf-8"))
            pend = {pid: x.get("first_verdict") for it in d["items"].values() if "final" in it for pid, x in it["final"]["points"].items() if x.get("pending")}
            d["meta"].update({"path": "anthropic batch(재시도 일부 미실행)", "pending_points": pend, "pending_as": "미확정(일치 아님으로 셈)" if suffix == "_v3p3" else "일치"})
            path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            if suffix == "_v3p3":
                print(f"[{t}] 미확정 요점 {len(pend)}: {pend}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
