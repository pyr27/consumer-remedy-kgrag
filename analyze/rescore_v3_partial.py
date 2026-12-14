#!/usr/bin/env python3
"""Batch 1회전 결과만으로 판정본을 만든다 (12-04 저자 지시 — Gemini를 더 충전하지 않으므로 근거 문장 재시도를 보낼 수 없다). 새 호출 없음.

    python analyze/rescore_v3_partial.py --set dev --runs <tag>[,<tag>]

Batch 캐시(results/v2/grade_v3_cache_batch.jsonl)에 있는 판정만 쓴다. 첫 판정의 근거 문장이 답변에 글자 그대로 없어 재시도가 필요했던 요점은
  재시도 결과가 캐시에 없으면 **'미확정'**으로 둔다(first_verdict에 첫 판정을 남긴다).
출력 두 벌: grade_v3_<run>_B_v3p3.json   — 미확정을 '미확정' 그대로(요약 지표에서는 일치가 아닌 것 = 누락으로 센 값, 하한)
           grade_v3_<run>_B_v3p3_hi.json — 미확정을 '일치'로 바꾼 값(상한). 요점마다 pending: true 표시.
개발·보류 세트만(rescore_v3와 같은 제한).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "analyze")]
import grade_v3 as G  # noqa: E402
import rescore_v3 as RS  # noqa: E402

OUT = ROOT / "results" / "v2"


class Pending(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["dev", "heldout", "final", "cases"])  # final·cases: 12-12 저자 지시(논문 주 수치를 B로)
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    G.CACHE = OUT / "grade_v3_cache_batch.jsonl"
    G._cache = None
    G._load_cache()  # 스레드가 읽기 전에 미리 읽는다(읽는 도중의 캐시를 다른 스레드가 보면 누락으로 보인다)

    def no_call(*_a, **_k):
        raise Pending()
    G._gemini_json = no_call
    orig = G.judge_point
    pending: list[str] = []
    for mode, suffix in (("미확정", "_v3p3"), ("일치", "_v3p3_hi")):
        def judge_point(which, prefix, answer, p, run=1, _mode=mode):
            try:
                return orig(which, prefix, answer, p, run)
            except Pending:
                first = G.ask(which, prefix, G.SUFFIX.format(ptype=p["유형"], sentence=p["요점 문장"], note=f"\n[판정 메모] {p['판정 메모']}" if p.get("판정 메모") else ""), run)["data"]
                if _mode == "미확정":
                    pending.append(p["point_id"])
                return {"verdict": _mode, "evidence": "", "reason": "근거 문장 재시도 미실행(Gemini 402) — 미확정", "retries": 0, "version": "",
                        "pending": True, "first_verdict": str(first.get("verdict", ""))}
        G.judge_point = judge_point
        sys.argv = ["rescore_v3.py", "--set", a.set, "--runs", a.runs, "--models", "B", "--suffix", suffix]
        RS.main()
    for t in a.runs.split(","):
        for suffix in ("_v3p3", "_v3p3_hi"):
            path = OUT / f"grade_v3_{t}_B{suffix}.json"
            d = json.loads(path.read_text(encoding="utf-8"))
            pend = {pid: x.get("first_verdict") for it in d["items"].values() if "final" in it for pid, x in it["final"]["points"].items() if x.get("pending")}
            d["meta"].update({"path": "batch(1회전만)", "pending_points": pend, "pending_as": "미확정(누락으로 셈)" if suffix == "_v3p3" else "일치"})
            path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            if suffix == "_v3p3":
                print(f"[{t}] 미확정 요점 {len(pend)}: {pend}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
