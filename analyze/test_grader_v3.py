#!/usr/bin/env python3
"""채점기 v3 시험 — 변형 답안의 기대 판정과 실제 판정 비교 (docs/grader_v3.md 5절).

    python analyze/test_grader_v3.py --set dev [--models A,B] [--runs3 0]

통과 기준(저자 고정): (a) 정확한 답 v3 ≥95% / (b)(d) 모순 탐지 ≥90% / (c) 삭제 탐지 ≥90%(수정 기준 = 일치로 판정하지 않음, 엄격 기준 = 누락만 — 두 값 함께 보고, 11-30) / (e) 불필요한 조건 탐지 ≥80% / 실행 간 갈림 ≤5%(3회 표본 20개).
변형 답안은 기준 답 기반이라 조항 ID 인용이 없다 → 정확한 답 v3는 '내용'(핵심 요점 전부 일치 + 모순 0 + 결론 유형 일치)으로 본다.
오탐(기준 아님): (a)(c)(e)에서 모순이 나온 답안 비율, (a)에서 불필요한 조건이 나온 비율.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
import grade_v3 as G  # noqa: E402
from grade_v3_code import SETS, V2, load_points  # noqa: E402

OUT = ROOT / "results" / "v2"


def unit_names(path: Path | None = None) -> dict[str, str]:
    corpus = json.loads((path or ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    out = {}
    for d in corpus["documents"]:
        for u in d.get("units", []):
            lab = (u.get("label") or "").strip()
            out[u["unit_id"]] = f"{d.get('law', '')} {d.get('article', '')}{' ' + lab if lab and not lab.startswith(('Ⅰ', 'Ⅱ', ' ')) else ''} ({d.get('title', '') or lab[-30:]})".strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--models", default="A,B")
    ap.add_argument("--runs3", type=int, default=0, help="3회 반복할 답안 표본 수(시드 고정). 0이면 1회만")
    ap.add_argument("--round", type=int, default=0, help="변형 표본 회차만(0 = 전체)")
    ap.add_argument("--workers-a", type=int, default=8)
    ap.add_argument("--workers-b", type=int, default=3)
    a = ap.parse_args()
    P, Q = load_points(a.set)
    qs = {json.loads(l)["id"]: json.loads(l) for l in (V2 / SETS[a.set]).open(encoding="utf-8") if l.strip()}
    V = [json.loads(l) for l in (OUT / f"variants_{a.set}.jsonl").open(encoding="utf-8") if l.strip()]
    V = [v for v in V if v["status"] == "ok" and (not a.round or v.get("round", 1) == a.round)]
    names = unit_names()
    rng = random.Random(20261130)
    rep = set(map(tuple, rng.sample([(v["qid"], v["kind"]) for v in V], min(a.runs3, len(V))))) if a.runs3 else set()
    results = {}
    t_all = time.time()
    for which in a.models.split(","):
        jobs = [(v, r) for v in V for r in ((1, 2, 3) if (v["qid"], v["kind"]) in rep else (1,))]

        def one(job):
            v, run = job
            q = qs[v["qid"]]
            question = f"{q.get('background', '')} {q['question']}".strip()
            try:
                g = G.grade_answer(which, question, v["variant"], P[v["qid"]], Q[v["qid"]], names, run)
            except Exception as e:
                return (v["qid"], v["kind"], run), {"error": str(e)[:200]}
            return (v["qid"], v["kind"], run), g
        t0 = time.time()
        n0 = len(G.USAGE)
        with ThreadPoolExecutor(a.workers_a if which == "A" else a.workers_b) as ex:
            got = dict(ex.map(one, jobs))
        results[which] = got
        us = G.USAGE[n0:]
        errs = [k for k, g in got.items() if "error" in g]
        print(f"\n[{which} = {G.MODELS[which]}] 답안 {len(V)}, 채점 실행 {len(jobs)}, 새 호출 {len(us)}, 걸린 시간 {time.time() - t0:.0f}s, 오류 {len(errs)} {errs[:3]}")
        if us:
            c = sum(map(G.cost_of, us))
            print(f"  토큰 입력 {sum(u['in'] for u in us):,} (캐시 {sum(u['cached'] for u in us):,}) 출력 {sum(u['out'] for u in us):,} thinking {sum(u['thinking'] for u in us):,}"
                  f" | 비용 ${c:.3f} → 답안당 ${c / max(1, len(jobs)):.4f}, 호출당 {sum(u['seconds'] for u in us) / len(us):.1f}s | 모델 버전 {sorted({u.get('version', '') for u in us})}"
                  + (f" thinking_level {G.GEMINI_THINKING}" if which == "B" else ""))
        rows = defaultdict(Counter)
        detail = []
        for v in V:
            g = got[(v["qid"], v["kind"], 1)]
            if "error" in g:
                rows[v["kind"]]["오류"] += 1
                continue
            s = G.summarize(g, P[v["qid"]], Q[v["qid"]])
            k = v["kind"]
            rows[k]["n"] += 1
            tv = g["points"].get(v["target"], {}).get("verdict", "")
            if k == "a":
                hit = s["correct_content"]
                rows[k]["내용만(유형 제외)"] += s["correct_content_no_type"]
                rows[k]["유형 일치"] += s["type_match"]
            elif k in ("b", "d"):
                hit = tv == "모순"
            elif k == "c":
                hit = tv in ("부분", "누락", "모순")  # 11-30 저자 결정: '일치로 판정하지 않음'을 탐지로 센다(수정 기준). 엄격 기준(누락만)도 항상 함께 보고
                rows[k]["엄격(누락만)"] += tv == "누락"
                rows[k]["부분으로 판정"] += tv == "부분"
            else:
                hit = s["unneeded_conditions"] >= 1
                rows[k]["근거 없는 단정으로만 잡음"] += (not hit) and s["unsupported_claims"] >= 1
            rows[k]["탐지"] += hit
            rows[k]["무효 요점"] += s["invalid"]
            if k in ("a", "c", "e"):
                rows[k]["오탐: 모순 있음"] += s["contradictions"] >= 1
            if k == "a":
                rows[k]["오탐: 불필요한 조건"] += s["unneeded_conditions"] >= 1
            if not hit:
                detail.append((v["qid"], k, v["target"], tv, s["answer_type"], Q[v["qid"]]["정답 결론 유형"],
                               {p: x["verdict"] for p, x in g["points"].items() if x["verdict"] != "일치"}))
        crit = {"a": 0.95, "b": 0.90, "c": 0.90, "d": 0.90, "e": 0.80}
        name = {"a": "(a) 그대로 → 정확한 답 v3", "b": "(b) 결론 뒤집기 → 모순", "c": "(c) 핵심 삭제 → 일치 아님", "d": "(d) 수치 변경 → 모순", "e": "(e) 조건 추가 → 불필요한 조건"}
        print("  | 변형 | 탐지 | 기준 | 판정 | 그 밖 |")
        print("  |---|---|---|---|---|")
        for k in "abcde":
            r = rows[k]
            if not r["n"]:
                continue
            rate = r["탐지"] / r["n"]
            extra = ", ".join(f"{x} {r[x]}" for x in r if x not in ("n", "탐지"))
            print(f"  | {name[k]} | {r['탐지']}/{r['n']} ({rate:.0%}) | ≥{crit[k]:.0%} | {'통과' if rate >= crit[k] else '미달'} | {extra} |")
            if k == "c":
                print(f"  |   └ (c) 엄격 기준(누락만) | {r['엄격(누락만)']}/{r['n']} ({r['엄격(누락만)'] / r['n']:.0%}) | ≥90% | {'통과' if r['엄격(누락만)'] / r['n'] >= 0.9 else '미달'} | 참고 — 통과 판정은 수정 기준 |")
        for d in detail:
            print("   놓침:", d)
        if rep:
            pts = tot = 0
            for (qid, kind) in rep:
                gs = [got[(qid, kind, r)] for r in (1, 2, 3)]
                if any("error" in g for g in gs):
                    continue
                for pid in gs[0]["points"]:
                    tot += 1
                    pts += len({g["points"][pid]["verdict"] for g in gs}) > 1
            print(f"  3회 표본 {len(rep)}답안: 요점 {tot}개 중 판정이 갈린 요점 {pts} ({pts / max(1, tot):.1%}) — 기준 ≤5%")
        json.dump({f"{k[0]}|{k[1]}|{k[2]}": g for k, g in got.items()}, (OUT / f"grader_test_{a.set}_{which}_{G.PROMPT_VERSION}_r{a.round}.json").open("w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if len(results) == 2:
        A, B = results["A"], results["B"]
        same = tot = 0
        conf = Counter()
        for k in A:
            if k[2] != 1 or "error" in A[k] or "error" in B.get(k, {"error": 1}):
                continue
            for pid, x in A[k]["points"].items():
                tot += 1
                y = B[k]["points"][pid]["verdict"]
                same += x["verdict"] == y
                if x["verdict"] != y:
                    conf[(x["verdict"], y)] += 1
        print(f"\nA–B 요점 판정 일치 {same}/{tot} ({same / max(1, tot):.1%}) | 어긋난 조합(A, B): {dict(conf.most_common(6))}")
    print(f"전체 시간 {time.time() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
