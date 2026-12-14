#!/usr/bin/env python3
"""최종 48 — 조건별 명시 근거 재현·전부 포함, 시간, 비용 (12-04 봉인 해제 뒤, 모델 호출 없음).

    python analyze/final_retrieval_report.py [--out results/v2/report_final_retrieval.txt]

묶음은 실행 파일(results/v2/run_<tag>.json)의 provided_units에서 읽는다(조건마다 두 실행이 같은 묶음인지도 확인).
명시 근거 = questions_final.jsonl의 contexts(v1 말뭉치 ID). v2 복원 그래프에는 별표 Ⅱ 조각(stdg-b2-*)이 없으므로 두 값을 함께 낸다:
  엄격 = ID가 그대로 묶음에 있음 / 대응 = 그 조각을 담은 복원 단위(data/stdg_restore_map.csv의 old_ids)가 하나라도 묶음에 있으면 든 것으로 봄.
v1 그래프 조건은 두 값이 같다. 답변 내용은 읽지 않는다(토큰 수·시간만).
정답 칸 'a|b'(12-04 저자 결정, 둘 중 하나면 충족)는 필요 근거와 같은 식으로 센다(analyze/gold_ids.py). 분모는 칸 수.
MAP_OVERRIDE: 저자가 대응 단위를 정한 조각(12-04: stdg-b2-246 → stdr-item-04-11-r27만).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from gold_ids import alts, tok_hit  # noqa: E402

MAP_OVERRIDE = {"stdg-b2-246": {"stdr-item-04-11-r27"}}  # 12-04 저자: kca_0546 정답 교체, v2 조건에서는 r27로 대응
OUT = ROOT / "results" / "v2"
CONDS = [("(1) 검색 없음", "fin1_noret"), ("(2) 범위 없는 flat 61", "fin2_noroute61"), ("(3) 라우팅 + flat(B1) 61", "fin3_b1_61"),
         ("(4) 라우팅 + 그래프 fill61", "fin4_fill61"), ("(5) v2-final", "fin5_v2final"), ("(6) v1 원본", "fin6_v1")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/v2/report_final_retrieval.txt")
    a = ap.parse_args()
    qs = [json.loads(l) for l in (ROOT / "data" / "v2" / "questions_final.jsonl").open(encoding="utf-8") if l.strip()]
    gold = {q["id"]: list(q["contexts"]) for q in qs}
    new_of = defaultdict(set)
    with (ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for o in r["old_ids"].split():
                new_of[o].add(r["new_id"])
    new_of.update(MAP_OVERRIDE)
    # 시간·비용: 호출 기록(results/call_log.jsonl)의 생성 호출을 (문항, 입력 토큰, 출력 토큰)으로 실행에 맞춘다(기록에 실행 이름이 없어서)
    logrows = defaultdict(list)
    for line in (ROOT / "results" / "call_log.jsonl").open(encoding="utf-8"):
        if '"generate' in line and line >= '{"ts": "2026-12-04T11:4':
            r = json.loads(line)
            if r.get("ok") and r.get("qid") in gold:
                logrows[(r["qid"], r["in"] + r.get("cached", 0), r["out"])].append(r)
    cost_total = 0.0
    one = [i for i in gold if len(gold[i]) == 1]
    many = [i for i in gold if len(gold[i]) >= 2]
    total = sum(len(g) for g in gold.values())
    L = [f"최종 48 — 조건별 묶음과 명시 근거(근거 {total}개, 근거 1개 {len(one)}문항 · 2개+ {len(many)}문항). 검색 수치는 코드 집계, 답변 내용은 읽지 않음.",
         "엄격 = 정답 ID 그대로 / 대응 = 별표 Ⅱ 조각(stdg-b2)은 그 조각을 담은 복원 단위가 묶음에 있으면 인정(v2 그래프 조건에만 차이가 난다).", "",
         "| 조건 | 실행 | 묶음 같음(1·2회) | 묶음 크기 중앙값 | 재현(엄격) | 재현(대응) | 전부 포함(대응) | 근거 1개 | 근거 2개+ | 첫 글자 중앙값(초) 1·2회 | 전체 중앙값(초, 맞춘 호출 수) 1·2회 | 생성 비용(두 실행) | 입력·출력 토큰(두 실행 합) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, tag in CONDS:
        runs = []
        for r in (1, 2):
            p = OUT / f"run_{tag}_r{r}.json"
            runs.append({x["id"]: x for x in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else None)
        done = [r for r in runs if r and len(r) == len(qs)]
        if not done:
            L.append(f"| {name} | 0/2 | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        packs = {i: done[0][i]["provided_units"] for i in gold}
        same = "해당 없음" if tag == "fin1_noret" else ("같음" if len(done) == 2 and all(done[1][i]["provided_units"] == packs[i] for i in gold) else ("1회만" if len(done) < 2 else "다름"))
        sums = []
        for r in (1, 2):
            p = OUT / f"summary_{tag}_r{r}.json"
            sums.append(json.loads(p.read_text(encoding="utf-8")).get("config", {}) if p.exists() else {})
        tin = sum(x.get("tokens_in_out", [0, 0])[0] for run in done for x in run.values() if x.get("tokens_in_out"))
        tout = sum(x.get("tokens_in_out", [0, 0])[1] for run in done for x in run.values() if x.get("tokens_in_out"))
        tts, tss, cost = [], [], 0.0
        for run in done:
            rows = [logrows[(i, x["tokens_in_out"][0], x["tokens_in_out"][1])][0] for i, x in run.items() if x.get("tokens_in_out") and logrows.get((i, x["tokens_in_out"][0], x["tokens_in_out"][1]))]
            cost += sum(r["cost_usd"] for r in rows)
            tts.append(f"{statistics.median(r.get('ttft') or 0 for r in rows):.1f}" if rows else "-")
            tss.append(f"{statistics.median(r['seconds'] for r in rows):.1f}({len(rows)})" if rows else "-")
        cost_total += cost
        tt, ts = " · ".join(tts), " · ".join(tss) + f" | ${cost:.2f}"
        if tag == "fin1_noret":
            L.append(f"| {name} | {len(done)}/2 | {same} | 0 | 해당 없음 | 해당 없음 | 해당 없음 | - | - | {tt} | {ts} | {tin:,} · {tout:,} |")
            continue
        strict = sum(tok_hit(t, packs[i]) for i in gold for t in gold[i])
        hitm = {i: [any(u in packs[i] or bool(new_of.get(u, set()) & set(packs[i])) for u in alts(t)) for t in gold[i]] for i in gold}
        full = [i for i in gold if all(hitm[i])]
        L.append(f"| {name} | {len(done)}/2 | {same} | {statistics.median(len(p) for p in packs.values()):.0f} | {strict}/{total} | {sum(map(sum, hitm.values()))}/{total} | {len(full)}/{len(gold)} | "
                 f"{sum(i in full for i in one)}/{len(one)} | {sum(i in full for i in many)}/{len(many)} | {tt} | {ts} | {tin:,} · {tout:,} |")
    L += ["", f"생성 비용 합계(호출 기록에 맞춘 호출만): ${cost_total:.2f}. 시간은 네 묶음을 동시에 돌린 상태에서 잰 값이다."]
    (ROOT / a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
