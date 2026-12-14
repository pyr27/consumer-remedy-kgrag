#!/usr/bin/env python3
"""결론 유형 판정(채점기 v3p3의 TYPE 호출)을 사람 채점과 비교한다. python analyze/type_check_v3.py [--sheet human_v3_answers.csv]"""
import argparse, csv, json, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
import grade_v3 as G
from agreement_v3 import kappa
from grade_v3_code import load_points
TCOL = "답변 결론 유형(확정/조건부/보류)"
ap = argparse.ArgumentParser(); ap.add_argument("--sheet", default="human_v3_answers.csv"); a = ap.parse_args()
P, Q = load_points("dev")
rows = [r for r in csv.DictReader((ROOT / "data" / "v2" / a.sheet).open(encoding="utf-8-sig")) if r[TCOL].strip()]
def one(r):
    return r["qid"], G.judge_type("B", r["질문"], r["답변(시스템)"])
with ThreadPoolExecutor(4) as ex:
    got = dict(ex.map(one, rows))
pairs = [(r[TCOL].strip(), got[r["qid"]]["answer_type"]) for r in rows]
print(f"프롬프트 {G.PROMPT_VERSION} | 사람–B 결론 유형 일치 {sum(x == y for x, y in pairs)}/{len(pairs)}, κ {kappa(pairs):.2f} | 혼동(사람, B) {dict(Counter(pairs))}")
print(f"정답 유형과 일치: 사람 {sum(r[TCOL].strip() == Q[r['qid']]['정답 결론 유형'] for r in rows)}/{len(rows)}, B {sum(got[r['qid']]['answer_type'] == Q[r['qid']]['정답 결론 유형'] for r in rows)}/{len(rows)}")
for r in rows:
    g = got[r["qid"]]
    if g["answer_type"] != r[TCOL].strip():
        print(f"  {r['qid']} 사람 {r[TCOL].strip()} / B {g['answer_type']} | 결론: {g['core_conclusion'][:90]} | 가르는 사실: {g['deciding_fact'][:90]}")
