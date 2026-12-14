#!/usr/bin/env python3
"""저장된 답변을 채점기 v3로 재채점한다 (docs/grader_v3.md 7절). 생성·검색 호출 없음. 개발·보류 전용(최종 48은 봉인).

    python analyze/rescore_v3.py --set dev --runs v9_s55_graph_fill61_dev,v9_s55_graph_pack40_dev --models B,A
    python analyze/rescore_v3.py --set dev --runs v9_s55_graph_fill61_dev --models B --rep 3 --ids kca_0172,...   # 3회 반복(다수결)

답변 = run 파일의 model_answer(화면에 나가는 글). 꼬리 결론 유형은 루프 실행이면 loop.answers_raw에서 읽는다
  (…_1st 태그는 같은 실행의 1차 답변이므로 짝 실행 파일의 answers_raw[0]).
출력: results/v2/grade_v3_<run>_<A|B>.json — 문항별 {runs: [회차별 판정], final: 대표 판정(1회면 그것, 3회면 요점별 다수결), summary, code}.
  다수결: 요점마다 3회 중 2회 이상 나온 판정, 셋이 다 다르면 2번째로 엄한 것(모순 > 누락 > 부분 > 일치 순의 가운데). 결론 유형·초과 주장은 1회차 것.
정확한 답 v3 '내용' = 핵심 요점 전부 일치 + 모순 0 + 결론 유형 일치, '내용+근거' = 내용 + 명시 근거 전부 인용(코드 검사).
주 판정은 B(gemini-4-hydrogen), A(gpt-4o)는 참고용(11-30 저자 확정).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
import grade_v3 as G  # noqa: E402
from grade_v3_code import code_check, load_points, tail_type  # noqa: E402
from test_grader_v3 import unit_names  # noqa: E402

OUT = ROOT / "results" / "v2"
SEVERITY = ["일치", "부분", "누락", "모순"]


def load_run(tag: str) -> list[dict]:
    return json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))


def tails_for(tag: str, runs: list[dict]) -> dict[str, str]:
    """문항별 꼬리 결론 유형(없으면 '')."""
    out = {}
    src, pick = runs, -1
    if tag.endswith("_1st") and (OUT / f"run_{tag[:-4]}.json").exists():
        src, pick = load_run(tag[:-4]), 0
    for r in src:
        raw = (r.get("loop") or {}).get("answers_raw") or []
        out[r["id"]] = tail_type(raw[pick]) if raw else ""
    return {r["id"]: out.get(r["id"], "") or tail_type(r["model_answer"]) for r in runs}


def majority(gs: list[dict]) -> dict:
    if len(gs) == 1:
        return gs[0]
    pts = {}
    for pid in gs[0]["points"]:
        vs = [g["points"][pid]["verdict"] for g in gs]
        top, n = Counter(vs).most_common(1)[0]
        if n < 2:
            top = sorted(vs, key=lambda v: SEVERITY.index(v) if v in SEVERITY else 9)[1]
        base = next(g["points"][pid] for g in gs if g["points"][pid]["verdict"] == top)
        pts[pid] = {**base, "votes": vs}
    return {**gs[0], "points": pts}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["dev", "heldout", "final", "cases"])  # final: 최종 48(요점표 고정 뒤)
    ap.add_argument("--runs", required=True, help="쉼표로 run 태그(results/v2/run_<태그>.json)")
    ap.add_argument("--models", default="B,A")
    ap.add_argument("--rep", type=int, default=1, choices=[1, 3])
    ap.add_argument("--ids", default="")
    ap.add_argument("--suffix", default="", help="출력 파일 이름 뒤에 붙임(예: _rep3)")
    ap.add_argument("--workers-a", type=int, default=8)
    ap.add_argument("--workers-b", type=int, default=4)
    a = ap.parse_args()
    P, Q = load_points(a.set)
    _corpora: dict[str, tuple] = {}

    def corpus_for(tag: str) -> tuple:
        """실행 요약에 적힌 말뭉치(v2 그래프 묶음이면 legal_corpus_v2.json)로 조항 대응표·유효 ID를 만든다. 없으면 v1 말뭉치."""
        cp = ROOT / "data" / "legal_corpus.json"
        sp = OUT / f"summary_{tag}.json"
        if sp.exists():
            c = (json.loads(sp.read_text(encoding="utf-8")).get("config") or {}).get("corpus")
            if c and Path(c).exists():
                cp = Path(c)
        if str(cp) not in _corpora:
            corpus = json.loads(cp.read_text(encoding="utf-8"))
            _corpora[str(cp)] = (unit_names(cp), {u["unit_id"] for d in corpus["documents"] for u in d.get("units", [])})
        return _corpora[str(cp)]
    want = set(filter(None, a.ids.split(",")))
    for tag in a.runs.split(","):
        runs = [r for r in load_run(tag) if r["id"] in Q and (not want or r["id"] in want)]
        tails = tails_for(tag, runs)
        names, valid = corpus_for(tag)
        for which in a.models.split(","):
            def one(r):
                q = f"{r.get('background', '')} {r['question']}".strip()
                if r.get("clarify_block"):  # 되묻기 조건(12-03 저자 결정 5): 확인 문답을 질문 칸에 붙인다. 비교 조건의 run에는 이 칸이 없다
                    q += "\n\n" + r["clarify_block"]
                if G.calllog:
                    G.calllog.set_qid(r["id"])
                try:
                    return r["id"], [G.grade_answer(which, q, r["model_answer"], P[r["id"]], Q[r["id"]], names, k) for k in range(1, a.rep + 1)]
                except Exception as e:
                    return r["id"], {"error": str(e)[:300]}
            t0, n0 = time.time(), len(G.USAGE)
            with ThreadPoolExecutor(a.workers_a if which == "A" else a.workers_b) as ex:
                got = dict(ex.map(one, runs))
            us = G.USAGE[n0:]
            cost = sum(map(G.cost_of, us))
            items, agg = {}, Counter()
            for r in runs:
                i = r["id"]
                if isinstance(got[i], dict):
                    items[i] = got[i]
                    agg["오류"] += 1
                    continue
                final = majority(got[i])
                s = G.summarize(final, P[i], Q[i], tails[i])
                c = code_check(r["model_answer"], P[i], Q[i], r.get("provided_units"), valid)
                s["correct_full"] = s["correct_content"] and c["explicit"]["all_cited"]
                s["correct_full_no_type"] = s["correct_content_no_type"] and c["explicit"]["all_cited"]  # 12-02 대표 수치: 유형을 뺀 내용+근거
                s["correct_full_eq"] = s["correct_content"] and c["explicit"]["all_cited_eq"]
                s["correct_full_needed"] = s["correct_content"] and c["needed"]["all_cited"]
                items[i] = {"runs": got[i], "final": final, "summary": s, "code": c}
                for k in ("correct_content", "correct_content_no_type", "correct_full", "correct_full_no_type", "harmful_v3", "evasion", "type_match"):
                    agg[k] += bool(s[k])
                agg["무효 요점"] += s["invalid"]
                if a.rep == 3:
                    agg["요점"] += len(final["points"])
                    agg["갈린 요점"] += sum(len(set(x["votes"])) > 1 for x in final["points"].values())
            meta = {"run": tag, "set": a.set, "judge": which, "model": G.MODELS[which], "prompt_version": G.PROMPT_VERSION, "rep": a.rep,
                    "thinking_level": G.GEMINI_THINKING if which == "B" else None, "reasoning": G.CFG_NAME.get(which), "new_calls": len(us), "cost_usd": round(cost, 4),
                    "seconds": round(time.time() - t0), "versions": sorted({u.get("version", "") for u in us})}
            path = OUT / f"grade_v3_{tag}_{which}{a.suffix}.json"
            if path.exists() and not us:  # 전부 캐시 적중이면 처음 채점했을 때의 비용 기록을 지우지 않는다
                old = json.loads(path.read_text(encoding="utf-8"))["meta"]
                meta.update({k: old[k] for k in ("new_calls", "cost_usd", "seconds", "versions") if k in old})
            path.write_text(json.dumps({"meta": meta, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
            n = len(runs)
            print(f"[{tag} · {which}] 문항 {n} | 유형 뺀 내용+근거 {agg['correct_full_no_type']} | 내용 {agg['correct_content']} · 내용+근거 {agg['correct_full']} · 유형 제외 {agg['correct_content_no_type']} · "
                  f"해로운 {agg['harmful_v3']} · 회피 {agg['evasion']} | 무효 요점 {agg['무효 요점']} 오류 {agg['오류']}"
                  + (f" | 3회 갈린 요점 {agg['갈린 요점']}/{agg['요점']} ({agg['갈린 요점'] / max(1, agg['요점']):.1%})" if a.rep == 3 else "")
                  + f" | 새 호출 {len(us)} ${cost:.3f} ({cost / max(1, n):.4f}/답변) {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
