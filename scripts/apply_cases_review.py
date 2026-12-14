#!/usr/bin/env python3
"""새 세트(12-05) 문항 검수 반영: data/v2/cases_review.csv의 저자 칸 → data/v2/questions_cases.jsonl.

    python scripts/apply_cases_review.py --check    # 무엇이 바뀌는지만 출력
    python scripts/apply_cases_review.py            # 반영(바꾸기 전 파일은 questions_cases_before_review.jsonl로 한 번만 남긴다)

저자 칸:
  '저자 판정(y/n)' — n이면 문항을 뺀다. 비우거나 y면 남긴다.
  '저자 수정(질문)'·'저자 수정(정답)' — 적으면 그 글로 바꾼다.
  '저자 수정(명시 근거)' — 적으면 v2 unit_id를 공백으로 나눠 그대로 쓴다('a|b' = 둘 중 하나). '없음'이면 빈 목록. 말뭉치(v2)에 없는 ID면 멈춘다.
질문이나 정답이 바뀐 문항은 출력에 표시한다 — 그 문항은 요점표 초안과 답변 생성을 다시 해야 한다(요점은 정답 글에서, 답변은 질문 글에서 나온다).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "v2"
sys.path[:0] = [str(ROOT)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    from evaluate_v2 import unit_table
    c2 = json.loads((ROOT / "data" / "legal_corpus_v2.json").read_text(encoding="utf-8"))
    T2 = unit_table({**c2, "documents": [d for d in c2["documents"] if not d.get("handmade")]})
    rmap = {r["new_id"]: r["old_ids"] for r in csv.DictReader((ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig"))}
    rows = {r["case_id"]: r for r in csv.DictReader((V2 / "cases_review.csv").open(encoding="utf-8-sig"))}
    qpath = V2 / "questions_cases.jsonl"
    qs = [json.loads(l) for l in qpath.open(encoding="utf-8") if l.strip()]
    out, dropped, redo, changed = [], [], [], []
    for q in qs:
        r = rows[q["id"]]
        verdict = r["저자 판정(y/n)"].strip().lower()
        if verdict == "n":
            dropped.append(q["id"])
            continue
        if verdict not in ("", "y"):
            raise SystemExit(f"[중단] {q['id']} 저자 판정 값 '{verdict}' — y 또는 n만")
        q = dict(q)
        if r["저자 수정(질문)"].strip() and r["저자 수정(질문)"].strip() != q["question"]:
            q["question"] = r["저자 수정(질문)"].strip()
            redo.append(f"{q['id']}(질문)")
        if r["저자 수정(정답)"].strip() and r["저자 수정(정답)"].strip() != q["answer"]:
            q["answer"] = r["저자 수정(정답)"].strip()
            redo.append(f"{q['id']}(정답)")
        g = r["저자 수정(명시 근거)"].strip()
        if g:
            gold = [] if g == "없음" else g.split()
            bad = [u for t in gold for u in t.split("|") if u not in T2]
            if bad:
                raise SystemExit(f"[중단] {q['id']} 말뭉치(v2)에 없는 ID {bad}")
            if gold != q["contexts"]:
                changed.append(f"{q['id']}: {' '.join(q['contexts']) or '-'} → {' '.join(gold) or '-'}")
                q["contexts"] = gold
                q["contexts_v1"] = ["|".join(rmap.get(u, u).replace(" ", "|") if u.startswith("stdr-") else u for u in t.split("|")) for t in gold]
                q["n_hops"] = len(gold)
        q["verified_by"] = "저자 검수"
        out.append(q)
    print(f"남는 문항 {len(out)} / 뺀 문항 {len(dropped)} {dropped}")
    print(f"명시 근거 바뀜 {len(changed)}" + "".join(f"\n  {c}" for c in changed))
    print(f"질문·정답 바뀜 {len(redo)} {redo}" + (" → 이 문항은 요점표 초안·답변 생성을 다시 한다" if redo else ""))
    if a.check:
        return 0
    b = V2 / "questions_cases_before_review.jsonl"
    if not b.exists():
        shutil.copy(qpath, b)
    with qpath.open("w", encoding="utf-8") as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"반영: {qpath.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
