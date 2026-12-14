#!/usr/bin/env python3
"""보류 세트 채점 검수 시트(make_score_review.py)를 반영해 최종 점수를 만든다.

저자 점수 = 시트의 결론·근거 열(비어 있으면 AI 판정 승인). AI 판정은 results/v2/judge_*.csv 원본에서 읽는다
(시트의 ai_* 열은 참고용이라 고쳐 써도 반영되지 않는다).
    python analyze/apply_score_review.py [--set heldout|heldout_v5]
    → data/v2/scores_<set>_author.csv (문항 × 조건, AI·저자 점수) + 조건별 표·AI-저자 일치율 출력
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from make_score_review import REVIEW_SETS, RUBRIC, V2, load


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="heldout", choices=list(REVIEW_SETS))
    args = ap.parse_args()
    CONDS = REVIEW_SETS[args.set]
    key = {r["답변번호"]: r["조건"]
           for r in csv.DictReader((V2 / f"score_review_{args.set}_key.csv").open(encoding="utf-8-sig"))}
    ai = {}
    for c, tags in CONDS.items():
        for t in tags:
            for i, r in load(t, "judge", RUBRIC[args.set]).items():
                ai[(c, i)] = r
    ids = {json.loads(l)["id"] for l in (V2 / "questions_heldout.jsonl").open(encoding="utf-8") if l.strip()}

    out = []
    for r in csv.DictReader((V2 / f"score_review_{args.set}.csv").open(encoding="utf-8-sig")):
        c = key[r["답변번호"]]
        a = ai[(c, r["faq_id"])]
        if r["faq_id"] not in ids:
            continue
        ac, ae, ab = int(a["conclusion"]), int(a["evidence"]), a["abstained"] == "True"
        hc = int(r["결론"]) if r["결론"].strip() else ac
        he = int(r["근거"]) if r["근거"].strip() else ae
        extra = {}
        if "answer_type" in a:  # r2: 저자가 답변 유형을 고쳤으면 그 값, 보류면 결론 0
            kind = r.get("답변유형", "").strip() or a["answer_type"]
            ab = kind == "보류"
            extra = {"ai_answer_type": a["answer_type"], "answer_type": kind,
                     "harmful": kind == "확정" and (hc == 0 or he == 0)}
        out.append({"id": r["faq_id"], "cond": c, "dispute_type": r["유형"], "abstained": ab, **extra,
                    "ai_conclusion": ac, "ai_evidence": ae, "conclusion": hc, "evidence": he,
                    "both_correct": hc == 2 and he == 2, "changed": (hc, he) != (ac, ae),
                    "verified_by": "author", "memo": r["메모"].strip()})

    path = V2 / f"scores_{args.set}_author.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    n = len(out)
    agree_c = sum(r["ai_conclusion"] == r["conclusion"] for r in out)
    agree_e = sum(r["ai_evidence"] == r["evidence"] for r in out)
    agree_b = sum((r["ai_conclusion"] == 2 and r["ai_evidence"] == 2) == r["both_correct"] for r in out)
    print(f"{n}행 → {path.name}. 저자가 바꾼 행 {sum(r['changed'] for r in out)}")
    print(f"AI-저자 일치: 결론 {agree_c}/{n} ({agree_c / n:.0%}), 근거 {agree_e}/{n} ({agree_e / n:.0%}), "
          f"'모두 정확' 여부 {agree_b}/{n} ({agree_b / n:.0%})")
    print(f"\n{'조건':16} {'n':>3} {'결론2':>5} {'모두 정확':>8} {'무관 근거':>8} {'거부':>4}   (AI 판정만: 결론2 / 모두 정확)")
    for c in CONDS:
        g = [r for r in out if r["cond"] == c]
        print(f"{c:16} {len(g):>3} {sum(r['conclusion'] == 2 for r in g):>5} {sum(r['both_correct'] for r in g):>8} "
              f"{sum(r['evidence'] == 0 and not r['abstained'] for r in g):>8} {sum(r['abstained'] for r in g):>4}"
              f"   ({sum(r['ai_conclusion'] == 2 for r in g)} / "
              f"{sum(r['ai_conclusion'] == 2 and r['ai_evidence'] == 2 for r in g)})")
    print("\n유형별 결론·근거 모두 정확:", {c: dict(Counter(r["dispute_type"] for r in out if r["cond"] == c and r["both_correct"]))
                                    for c in CONDS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
