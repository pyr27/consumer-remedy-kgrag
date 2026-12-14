#!/usr/bin/env python3
"""사후 모의 계산: 검색 실패 시 LLM 단독(검색 없음) 답변으로 전환 (12-07 저자 지시). 모델 호출 없음.

    python analyze/fallback_sim.py     # → results/v2/fallback_sim.json, results/v2/report_fallback_sim.md

정의는 docs/fallback_sim.md 1절(계산 전에 적고 커밋함). 새 세트 결과를 본 뒤 설계한 사후 계산이고, 실제 시스템으로 생성·채점하지 않았다.
- 신호(v2 답변만 봄): (a) 첫 문단 유보 문구 유무 (b) 답변 전체 유보 문구 수 (c) 인용한 서로 다른 조문 ID 수. (d) 검색 점수는 저장돼 있지 않아 뺐다.
- 규칙은 개발 42(v20_cand_m5o_r1_dev × v18_noretrieval_dev)에서 C2 핵심 점수 최대로 고르고, 동점은 핵심 모순 ↓ → 전환 비율 ↓ → 신호 수 ↓ → 후보 순서.
- 고른 규칙을 그대로 최종 48(1·2회차)과 새 세트 30에 적용한다. 조합에서 LLM 단독으로 바뀐 문항은 내용+근거를 '근거 없음'으로 센다.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from gold_ids import alts  # noqa: E402
from grade_v3_code import load_points  # noqa: E402
from score_points_v3 import metrics  # noqa: E402

OUT = ROOT / "results" / "v2"
UNSURE = re.compile(r"확인할 수 없|확인되지 않|확인이 어렵|자료에 없|자료만으로는|판단하기 어렵|단정하기 어렵|알 수 없")
ID_RE = re.compile(r"\[([a-z]+[0-9a-z_\-|]*?(?:-[0-9a-z_]+)+)\]")  # cases_failure.py와 같다
MAP_OVERRIDE = {"stdg-b2-246": {"stdr-item-04-11-r27"}}  # paper_tables_final.py와 같다

SETS = {
    "dev": ("개발 42", "questions_faq.jsonl", [("1회차", "v20_cand_m5o_r1_dev", "v18_noretrieval_dev")]),
    "final": ("최종 48", "questions_final.jsonl", [("1회차", "fin5_v2final_r1", "fin1_noret_r1"), ("2회차", "fin5_v2final_r2", "fin1_noret_r2")]),
    "cases": ("새 세트 30", "questions_cases.jsonl", [("1회차", "cas5_v2final_r1", "cas1_noret_r1")]),
}


def new_of_map():
    m = defaultdict(set)
    for r in csv.DictReader((ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig")):
        for o in r["old_ids"].split():
            m[o].add(r["new_id"])
    m.update(MAP_OVERRIDE)
    return m


def mapped_hit(tok: str, pool: set, new_of) -> bool:
    return any(u in pool or bool(new_of.get(u, set()) & pool) for u in alts(tok))


def signals(answer: str) -> dict:
    a = (answer or "").strip()
    first = a.split("\n\n", 1)[0]
    return {"a": int(bool(UNSURE.search(first))), "b": len(UNSURE.findall(a)), "c": len(set(ID_RE.findall(a)))}


def candidates(maxb: int, maxc: int) -> list[tuple[str, int, callable]]:
    """(이름, 신호 수, 판정 함수). 순서가 동점 처리의 마지막 기준이다."""
    single = [("(a)=1", lambda s: s["a"] == 1)]
    single += [(f"(b)≥{t}", (lambda t: lambda s: s["b"] >= t)(t)) for t in range(1, maxb + 1)]
    single += [(f"(c)≤{t}", (lambda t: lambda s: s["c"] <= t)(t)) for t in range(0, maxc + 1)]
    out = [(n, 1, f) for n, f in single]
    sig = lambda n: n[1]
    for i, (n1, f1) in enumerate(single):
        for n2, f2 in single[i + 1:]:
            if sig(n1) == sig(n2):
                continue
            out.append((f"{n1} AND {n2}", 2, (lambda f1, f2: lambda s: f1(s) and f2(s))(f1, f2)))
            out.append((f"{n1} OR {n2}", 2, (lambda f1, f2: lambda s: f1(s) or f2(s))(f1, f2)))
    return out


def load_run(tag: str) -> dict:
    return {r["id"]: r for r in json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))}


def load_grade(tag: str) -> dict:
    return json.loads((OUT / f"grade_v3_{tag}_C2_v3p3.json").read_text(encoding="utf-8"))["items"]


def evaluate(Gv, Gn, P, Q, gold, new_of, switch: set) -> dict:
    G = {i: (Gn[i] if i in switch else Gv[i]) for i in Q}
    m = metrics(G, P, Q)
    with_gold = [i for i in Q if gold.get(i)]
    full = sum(i not in switch and bool(Gv[i]["summary"]["correct_content_no_type"])
               and all(mapped_hit(t, set(Gv[i]["code"]["cited"]), new_of) for t in gold[i]) for i in with_gold)
    m["내용+근거(대응)"] = full
    m["명시 근거 있는 문항"] = len(with_gold)
    m["전환"] = len(switch)
    return m


def main() -> int:
    new_of = new_of_map()
    data = {"rule": None, "dev_candidates": [], "results": []}
    ctx = {}
    for key, (name, qf, pairs) in SETS.items():
        P, Q = load_points(key)
        qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "v2" / qf).open(encoding="utf-8") if l.strip()}
        gold = {i: list(qs[i]["contexts"]) for i in Q}
        ctx[key] = (name, P, Q, gold, pairs)

    # 개발 42에서 규칙 고르기
    name, P, Q, gold, pairs = ctx["dev"]
    _, vtag, ntag = pairs[0]
    R, Gv, Gn = load_run(vtag), load_grade(vtag), load_grade(ntag)
    S = {i: signals(R[i]["model_answer"]) for i in Q}
    maxb, maxc = max(s["b"] for s in S.values()), max(s["c"] for s in S.values())
    best = None
    for idx, (rname, nsig, f) in enumerate(candidates(maxb, maxc)):
        sw = {i for i in Q if f(S[i])}
        m = evaluate(Gv, Gn, P, Q, gold, new_of, sw)
        key = (-m["점수 core"], m["핵심 모순"], len(sw), nsig, idx)
        data["dev_candidates"].append({"rule": rname, "score_core": m["점수 core"], "core_match": m["핵심 일치"], "core_contra": m["핵심 모순"], "switch": len(sw)})
        if best is None or key < best[0]:
            best = (key, rname, f)
    _, rule_name, rule = best
    data["rule"] = rule_name
    data["dev_signal_max"] = {"b": maxb, "c": maxc}

    # 적용
    L = ["# 검색 실패 시 LLM 단독 전환 — 사후 모의 계산 결과", "",
         "> **새 세트 결과를 본 뒤 설계한 사후 모의 계산이며, 실제 시스템으로 생성·채점하지 않았다.** 기존 답변과 C2 판정본(AI 채점)만 조합했다. 모델 호출 없음.", "",
         f"- 개발 42에서 고른 규칙: **{rule_name}** (후보 {len(data['dev_candidates'])}개, 개발 42 관측 최댓값 (b) {maxb} · (c) {maxc}).", ""]
    for key, (name, P, Q, gold, pairs) in ctx.items():
        for rnd, vtag, ntag in pairs:
            R, Gv, Gn = load_run(vtag), load_grade(vtag), load_grade(ntag)
            S = {i: signals(R[i]["model_answer"]) for i in Q}
            sw = {i for i in Q if rule(S[i])}
            rows = [("v2만", evaluate(Gv, Gn, P, Q, gold, new_of, set())),
                    ("LLM 단독만", evaluate(Gv, Gn, P, Q, gold, new_of, set(Q))),
                    ("조합", evaluate(Gv, Gn, P, Q, gold, new_of, sw))]
            L += [f"## {name} {rnd} (`{vtag}` / `{ntag}`)", "",
                  "| 답변 | 전환 문항 | 핵심 요점 일치 | 핵심 모순 | 모순(부수 포함) | 점수: 핵심 | 점수: 전체 | 점수: 핵심(모순 0) | 점수: 전체(모순 0) | 유형 뺀 내용 | 내용+근거(대응) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for rn, m in rows:
                cite = "해당 없음(근거 없음)" if rn == "LLM 단독만" else f"{m['내용+근거(대응)']}/{m['명시 근거 있는 문항']}"
                L.append(f"| {rn} | {m['전환']}/{len(Q)} ({m['전환'] / len(Q):.0%}) | {m['핵심 일치']}/{m['핵심 요점']} | {m['핵심 모순']} | {m['모순(부수 포함)']} | "
                         f"{m['점수 core']:.3f} | {m['점수 all']:.3f} | {m['점수 core0']:.3f} | {m['점수 all0']:.3f} | {m['내용']}/{len(Q)} | {cite} |"
                         + (f" (미확정·무효 {m['미확정·무효']})" if m["미확정·무효"] else ""))
                data["results"].append({"set": name, "round": rnd, "v2": vtag, "noret": ntag, "answer": rn, **{k: v for k, v in m.items()}})
            L += ["", f"- 전환된 문항: {', '.join(sorted(sw)) or '없음'}", ""]
            data["results"].append({"set": name, "round": rnd, "switched": sorted(sw), "signals": S})
    top = sorted(data["dev_candidates"], key=lambda r: (-r["score_core"], r["core_contra"], r["switch"]))[:10]
    L += ["## 개발 42 후보 상위 10 (핵심 점수 순)", "", "| 규칙 | 핵심 점수 | 핵심 요점 일치 | 핵심 모순 | 전환 |", "|---|---|---|---|---|"]
    L += [f"| {r['rule']} | {r['score_core']:.3f} | {r['core_match']} | {r['core_contra']} | {r['switch']}/42 |" for r in top]
    (OUT / "fallback_sim.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "report_fallback_sim.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
