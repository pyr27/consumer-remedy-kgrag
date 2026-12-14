#!/usr/bin/env python3
"""2단계 후보 표와 3단계 채택 판정 (12-05, 규칙 docs/final_candidates.md — 결과 전에 고정). 모델 호출 없음.

    python analyze/eval_candidates.py [--A cA_m5o_r1_dev,cA_m5o_r2_dev] [--B cB_m5o_dev] [--D <tag>]

요점 지표: 판정 C2 판정본(grade_v3_<tag>_C2_v3p3.json), analyze/score_points_v3.metrics. AI 채점, 각 1회 채점.
비용: 생성 호출의 정가(data/pricing.yaml, rag/calllog._cost). 기준 회차는 호출 기록에서 (문항, 입력·출력 토큰)으로 맞춘 값.
시간(생성 단계만, 초): 첫 글자·전체의 중앙값·p95(선형 보간). (A)의 첫 글자는 첫 답변의 첫 글자, 참고로 최종 답변의 첫 글자도.
출력: results/v2/report_candidates_1205.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "analyze")]
OUT = ROOT / "results" / "v2"
BASE = ["v20_cand_m5o_r1_dev", "v20_cand_m5o_r2_dev"]


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def cost(u: dict) -> float:
    from rag.calllog import _cost
    return _cost("claude-sonnet-5-5", u["input"] + u["cache_write"] + u["cache_read"], u["cache_read"], u["output"], 0, u["cache_write"])


def base_calls(tag: str) -> dict[str, dict]:
    """기준 실행의 생성 호출(호출 기록) — 문항 → {cost, ttft, seconds}."""
    run = json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))
    want = {r["id"]: tuple(r["tokens_in_out"]) for r in run}
    got = {}
    for line in (ROOT / "results" / "call_log.jsonl").open(encoding="utf-8"):
        c = json.loads(line)
        if c.get("provider") == "anthropic" and str(c.get("stage", "")).startswith("generate") and c.get("qid") in want \
                and (c["in"], c["out"]) == want[c["qid"]] and c.get("ttft") is not None:
            got[c["qid"]] = {"cost": c["cost_usd"], "ttft": c["ttft"], "seconds": c["seconds"]}
    assert len(got) == len(want), (tag, len(got), len(want))
    return got


def perq(tag: str, kind: str) -> dict[str, dict]:
    run = json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))
    out = {}
    if kind == "base" or kind == "D":
        return base_calls(tag)
    if kind == "A":
        b = base_calls(json.loads((OUT / f"summary_{tag}.json").read_text(encoding="utf-8"))["config"]["base_run"])
        for r in run:
            x = dict(b[r["id"]])
            rq = r.get("requery")
            x["first_final"] = x["ttft"]
            if rq:
                x["first_final"] = x["seconds"] + rq["ttft"]
                x["cost"] += cost(rq["usage"])
                x["seconds"] += rq["seconds"]
            out[r["id"]] = x
        return out
    if kind == "B":
        for r in run:
            t = r["two_step"]
            c = cost(t["step2"]["usage"]) + cost(t["step1"]["usage"]) + (cost(t["step1"]["first_try"]["usage"]) if "first_try" in t["step1"] else 0)
            out[r["id"]] = {"cost": c, "ttft": t["t_first"], "seconds": t["t_total"]}
        return out
    raise ValueError(kind)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", default="")
    ap.add_argument("--B", default="")
    ap.add_argument("--D", default="")
    a = ap.parse_args()
    from grade_v3_code import load_points
    from score_points_v3 import load, metrics
    P, Q = load_points("dev")
    groups = [("v2 기준(m5o)", "base", BASE)]
    for name, kind, tags in (("(A) 재요청", "A", a.A), ("(B) 두 단계 생성", "B", a.B), ("(D) 임베딩 교체", "D", a.D)):
        if tags:
            groups.append((name, kind, tags.split(",")))
    lines = ["# 2단계 후보 — 개발 42 (12-05)", "",
             "판정 C2(claude-opus-5-5 effort low, Batch, v3p3) 기준, **AI 채점, 각 1회 생성·1회 채점.** 규칙은 `docs/final_candidates.md`(결과 전에 고정).",
             "비용·시간은 생성 단계만(정가, 초). (A)의 첫 글자는 첫 답변의 첫 글자이고, 괄호 안은 최종 답변의 첫 글자(참고)다.", "",
             "| 후보 | 회차 | 핵심 요점 일치(/96) | 핵심 모순 | 모순(부수 포함) | 점수: 핵심 | 점수: 전체 | 점수: 핵심(모순 0) | 유형 뺀 내용+근거 | 문항당 비용($) | 첫 글자 중앙값·p95 | 전체 중앙값·p95 |",
             "|" + "---|" * 12]
    summ = {}
    for name, kind, tags in groups:
        ms, costs, firsts, finals, totals = [], [], [], [], []
        for t in tags:
            G = load(t, "C2")
            m = metrics(G, P, Q) if G else None
            pq = perq(t, kind)
            c = statistics.mean(x["cost"] for x in pq.values())
            f = [x["ttft"] for x in pq.values()]
            ff = [x.get("first_final", x["ttft"]) for x in pq.values()]
            s = [x["seconds"] for x in pq.values()]
            costs.append(c); firsts += f; finals += ff; totals += s
            if m:
                ms.append(m)
            ext = f" ({statistics.median(ff):.2f}·{pct(ff, .95):.2f})" if kind == "A" else ""
            lines.append(f"| {name} | {t} | " + (f"{m['핵심 일치']} | {m['핵심 모순']} | {m['모순(부수 포함)']} | {m['점수 core']:.3f} | {m['점수 all']:.3f} | {m['점수 core0']:.3f} | {m['내용+근거']} | "
                                               if m else "채점 전 | | | | | | | ") +
                         f"{c:.4f} | {statistics.median(f):.2f}·{pct(f, .95):.2f}{ext} | {statistics.median(s):.1f}·{pct(s, .95):.1f} |")
        if ms:
            summ[name] = {"core": statistics.mean(m["점수 core"] for m in ms), "contra_max": max(m["핵심 모순"] for m in ms),
                          "cost": statistics.mean(costs), "first_p95": pct(firsts, .95), "n": len(ms) == len(tags)}
    b = summ["v2 기준(m5o)"]
    lines += ["", f"기준: 핵심 점수 평균 {b['core']:.3f}(통과선 {b['core'] + 0.02:.3f}) · 핵심 모순 최댓값 {b['contra_max']} · 문항당 비용 {b['cost']:.4f}(2배 {2 * b['cost']:.4f}) · 첫 글자 p95 ≤ 5초", "",
              "| 후보 | 핵심 점수 | (a) 모순 ≤ 기준 최댓값 | (b) 점수 ≥ 기준 평균 + 0.02 | (c) 비용 ≤ 2배 · 첫 글자 p95 ≤ 5초 | 통과 |", "|---|---|---|---|---|---|"]
    passed = []
    for name, s in summ.items():
        if name.startswith("v2"):
            continue
        ca, cb, cc = s["contra_max"] <= b["contra_max"], s["core"] >= b["core"] + 0.02, s["cost"] <= 2 * b["cost"] and s["first_p95"] <= 5
        ok = ca and cb and cc and s["n"]
        passed += [(s["core"], name)] if ok else []
        lines.append(f"| {name} | {s['core']:.3f} | {'○' if ca else '×'} ({s['contra_max']}) | {'○' if cb else '×'} | {'○' if cc else '×'} ({s['cost']:.4f}, {s['first_p95']:.2f}초) | {'통과' if ok else '—'} |")
    lines += ["", f"채택: {max(passed)[1] if passed else '없음 — v2-final 그대로'}"]
    (OUT / "report_candidates_1205.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
