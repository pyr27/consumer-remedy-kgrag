#!/usr/bin/env python3
"""heldout_review.csv → data/v2/questions_heldout.jsonl

저자 확정 열(keep·contexts)이 채워진 행은 그것을, 비어 있으면 AI 사전 점검(ai_keep·ai_contexts)을 쓴다.
어느 쪽을 썼는지 verified_by에 남긴다: "author" 또는 "ai_precheck"(저자 검수 전 — 확정 수치로 쓰지 않는다).
정답(contexts)의 출처는 contexts_source에 따로 남긴다(11-12, 코드 리뷰 H3):
    author      저자가 contexts 열에 직접 적음
    auto_exact  contexts 빈칸 = 자동 추출(소비자원 답변이 인용한 조문) 승인. 추정 단위 없음
    auto_tfidf  contexts 빈칸 승인인데 조까지만 인용돼 항을 TF-IDF로 추정한 단위(contexts_추정 열)가 들어 있음
                → contexts_estimated에 그 단위 목록. 저자 재확정: python analyze/gold_reconfirm.py make

    python analyze/build_heldout.py

최종 테스트셋(11-08): AI 사전 점검 없이 저자만 검수한다(keep 열을 모든 행에 Y/N으로 채운다. 빈 행은 빠진다).
    python analyze/build_heldout.py --review data/v2/final_review.csv --out data/v2/questions_final.jsonl --source faq_final
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVIEW = ROOT / "data" / "v2" / "heldout_review.csv"
OUT = ROOT / "data" / "v2" / "questions_heldout.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", default=str(REVIEW))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--source", default="faq_heldout", help="문항의 source 값 (최종 테스트셋은 faq_final)")
    args = ap.parse_args()
    review, out_path = Path(args.review), Path(args.out)
    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    valid = {u["unit_id"] for d in corpus["documents"] for u in (d.get("units") or [])} | \
            {d["doc_id"] for d in corpus["documents"]}
    out, errors = [], []
    blank = 0
    for r in csv.DictReader(review.open(encoding="utf-8-sig")):
        blank += not (r["keep"].strip() or r["ai_keep"].strip())
        author = bool(r["keep"].strip())
        keep = (r["keep"] if author else r["ai_keep"]).strip().upper()
        if keep != "Y":
            continue
        ctx = (r["contexts"] if author and r["contexts"].strip() else r["ai_contexts"]).split()
        bad = [c for c in ctx if c not in valid]
        if bad:
            errors.append(f"{r['faq_id']}: 코퍼스에 없는 unit_id {bad}")
        by_author = author and bool(r["contexts"].strip())
        estimated = sorted(set((r.get("contexts_추정") or "").split()) & set(ctx))
        out.append({"id": r["faq_id"], "source": args.source, "background": "", "question": r["원 질문"].strip(),
                    "answer": r["정답(소비자원 답변)"].strip(), "contexts": ctx, "n_hops": len(ctx),
                    "dispute_type": r["dispute_type"], "verified_by": "author" if author else "ai_precheck",
                    "contexts_source": "author" if by_author else ("auto_tfidf" if estimated else "auto_exact"),
                    "note": (r["메모"] if author else r["ai_note"]).strip()})
        if estimated and not by_author:
            out[-1]["contexts_estimated"] = estimated
        if (r.get("동등 근거") or "").strip():  # 이 문항에서만 정답과 함께 인정할 조항: 'ecom-13-2=ecom-13-6 enf-20_2; …'
            eq = {}
            for pair in r["동등 근거"].split(";"):
                gold_u, alts = pair.split("=")
                eq[gold_u.strip()] = alts.split()
            bad_eq = [u for g, alts in eq.items() for u in [g, *alts] if u not in valid]
            if bad_eq or any(g not in ctx for g in eq):
                errors.append(f"{r['faq_id']}: 동등 근거 오류 {bad_eq or list(eq)}")
            out[-1]["equiv"] = eq
        if (r.get("채점 유의") or "").strip():  # 저자가 정한 채점 예외(예: 정답의 금액이 현행 조문과 다름) → judge.py가 정답 뒤에 붙인다
            out[-1]["grading_note"] = r["채점 유의"].strip()
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    if blank:
        print(f"[안내] keep·ai_keep이 모두 빈 행 {blank}개는 제외됨 (아직 검수하지 않은 행)", file=sys.stderr)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"{len(out)}문항 → {out_path.name}  검수: {dict(Counter(q['verified_by'] for q in out))}  "
          f"정답 출처: {dict(Counter(q['contexts_source'] for q in out))}  "
          f"유형: {dict(Counter(q['dispute_type'] for q in out))}  근거 수: {dict(sorted(Counter(q['n_hops'] for q in out).items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
