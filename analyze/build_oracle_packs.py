#!/usr/bin/env python3
"""Oracle 실험 묶음 (12-04 저자 지시) — 개발 42 전용, 모델 호출 없음.

    python analyze/build_oracle_packs.py [--base m5o] [--out results/kg/packs_oracle_1205.json]

(O1) o1 = 그 문항의 필요 근거(needed_gold_dev.csv 124 기준)와 명시 근거만
(O2) o2 = v2 후보 묶음(base의 fill61) + 거기서 빠진 필요 근거·명시 근거(뒤에 붙임)
필요 근거의 'a|b'(둘 중 하나면 충족)는 두 ID를 모두 넣는다. 명시 근거 가운데 v2 말뭉치에 없는 ID(옛 별표 조각)는 복원 대응표의 새 단위로 바꿔 넣고 목록으로 밝힌다.
필요 근거에 추가분이 없는 문항(필요 근거 = 명시 근거)은 목록으로 밝힌다 — 그 문항의 O1은 명시 근거만이다.
한계: 필요 근거는 저자 검수분(확신 높음만)이고 근거가 연결되지 않은 핵심 요점이 있어 완전한 정답 근거가 아니다.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="m5o")
    ap.add_argument("--out", default="results/kg/packs_oracle_1205.json")
    ap.add_argument("--set", default="dev", choices=["dev", "final"],
                    help="final = 최종 48(12-08 저자 지시, 분석 논문 B). 필요 근거가 없으므로 O1 = 명시 근거만. 'a|b'는 두 ID 모두, stdg-b2-246은 r27만(채점 대응과 같음)")
    a = ap.parse_args()
    base = json.loads((ROOT / "results" / "kg" / f"packs_v2eval_{a.base}.json").read_text(encoding="utf-8"))["packs"]
    corpus = json.loads((ROOT / "data" / "legal_corpus_v2.json").read_text(encoding="utf-8"))
    valid = {u["unit_id"] for d in corpus["documents"] for u in d.get("units", [])}
    new_of = defaultdict(list)
    with (ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for o in r["old_ids"].split():
                new_of[o].append(r["new_id"])
    if a.set == "final":
        new_of["stdg-b2-246"] = ["stdr-item-04-11-r27"]  # paper_tables_final.py MAP_OVERRIDE와 같다
        qs = [json.loads(l) for l in (ROOT / "data" / "v2" / "questions_final.jsonl").open(encoding="utf-8") if l.strip()]
        need = {q["id"]: {"필요 근거": " ".join(q["contexts"])} for q in qs}  # 필요 근거 없음 → 명시 근거만
    else:
        qs = [json.loads(l) for l in (ROOT / "data" / "v2" / "questions_faq.jsonl").open(encoding="utf-8") if l.strip()]
        need = {r["qid"]: r for r in csv.DictReader((ROOT / "data" / "v2" / "needed_gold_dev.csv").open(encoding="utf-8-sig"))}
    packs, no_extra, mapped, dropped = {}, [], [], []
    for q in qs:
        i = q["id"]
        if i not in need:
            continue
        gold = []
        for u in [x for t in q["contexts"] for x in t.split("|")] + [x for t in need[i]["필요 근거"].split() for x in t.split("|")]:
            if u in valid:
                us = [u]
            elif new_of.get(u):
                us = new_of[u]
                mapped.append((i, u, us))
            else:
                us = []
                dropped.append((i, u))
            gold += [x for x in us if x not in gold]
        if set(x for t in need[i]["필요 근거"].split() for x in t.split("|")) <= {x for t in q["contexts"] for x in t.split("|")}:
            no_extra.append(i)
        b = base[i]["fill61"]
        packs[i] = {"o1": gold, "o2": b + [u for u in gold if u not in b], "roles": base[i].get("roles", {}), "added_o2": [u for u in gold if u not in b]}
    out = {"graph": "v2", "base": a.base, "note": "O1 = 필요 근거 + 명시 근거만, O2 = v2 후보 묶음 + 빠진 필요·명시 근거", "no_extra_needed": no_extra,
           "mapped_old_ids": mapped, "dropped_ids": dropped, "packs": packs}
    (ROOT / a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    n1 = [len(p["o1"]) for p in packs.values()]
    n2 = [len(p["o2"]) for p in packs.values()]
    ad = [len(p["added_o2"]) for p in packs.values()]
    print(f"문항 {len(packs)} | O1 크기 합 {sum(n1)} (최소 {min(n1)}·중앙 {sorted(n1)[len(n1) // 2]}·최대 {max(n1)}) | O2 크기 최대 {max(n2)}, 덧붙인 근거 합 {sum(ad)} ({sum(x > 0 for x in ad)}문항)")
    print(f"필요 근거에 추가분이 없는 문항(O1 = 명시 근거만) {len(no_extra)}: {no_extra}")
    print(f"옛 ID → 복원 단위로 바꿔 넣음 {len(mapped)}: {mapped}")
    print(f"말뭉치에 없어 뺀 ID {len(dropped)}: {dropped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
