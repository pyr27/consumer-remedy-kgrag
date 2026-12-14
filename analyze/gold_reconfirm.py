#!/usr/bin/env python3
"""최종 테스트셋 정답 중 '자동 추정 단위를 빈칸 승인한 행'의 저자 재확정 시트 (11-12, 코드 리뷰 H3).

final_review.csv에서 저자가 contexts 열을 비워 둔 행은 자동 추출(ai_contexts)이 그대로 정답이 됐다. 그중 소비자원 답변이
조까지만 인용해 항을 TF-IDF로 추정한 단위(contexts_추정 열)가 든 행은, 저자가 원문과 대조해 확정했다는 기록이 없다.
이 스크립트는 그 행만 모아 좁은 시트를 만들고(make), 저자가 적은 확정 값을 final_review.csv의 contexts 열에 되돌린다(apply).

    python analyze/gold_reconfirm.py make            → data/v2/final_gold_reconfirm.csv
      저자: '저자 확정 contexts' 열에 최종 unit_id 목록을 공백으로 구분해 적는다.
            현재 정답이 그대로 맞으면 '현재 정답' 열의 값을 복사한다. 판단 기준: '추정 단위 원문'이 소비자원 답변의 해당 문장과
            같은 내용인가. 아니면 '추정 대상 조의 전체 항' 열에서 맞는 항의 unit_id로 바꾼다. 메모는 선택.
    python analyze/gold_reconfirm.py apply           → final_review.csv contexts 열 반영
    python analyze/build_heldout.py --review data/v2/final_review.csv --out data/v2/questions_final.jsonl --source faq_final

주의: 이 과정은 정답(소비자원 답변·인용 조문)만 다루고 시스템의 검색·답변 결과는 열지 않는다(봉인 유지).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "v2"
REVIEW = V2 / "final_review.csv"
SHEET = V2 / "final_gold_reconfirm.csv"
COLS = ["faq_id", "dispute_type", "원 질문", "정답(소비자원 답변)", "인용(원문)", "현재 정답", "추정 단위", "추정 단위 원문",
        "추정 대상 조의 전체 항(고를 때 참고)", "저자 확정 contexts", "메모"]


def unit_texts() -> dict[str, str]:
    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    out = {}
    for d in corpus["documents"]:
        head = f"{d.get('law', '')} {d.get('article', '')}({d.get('title', '')})"
        for u in d.get("units") or [{"unit_id": d["doc_id"], "text": d.get("text", "")}]:
            out[u["unit_id"]] = f"{head} {u.get('label', '')} {u['text']}".strip()
    return out


def read_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8-sig")))


def write_rows(path: Path, rows: list[dict], cols: list[str]) -> Path:
    """Excel이 파일을 잠갔으면 *_반영본.csv로 저장한다 (11-09에 있었던 일)."""
    try:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        return path
    except PermissionError:
        alt = path.with_name(path.stem + "_반영본.csv")
        with alt.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"[안내] {path.name}이 잠겨 있어 {alt.name}으로 저장했습니다. Excel을 닫고 파일명을 바꿔 주세요.", file=sys.stderr)
        return alt


def cmd_make(args) -> int:
    texts = unit_texts()
    rows, out = read_rows(Path(args.review)), []
    for r in rows:
        keep = (r["keep"] or r["ai_keep"]).strip().upper()
        if keep != "Y" or r["contexts"].strip():
            continue  # 저자가 직접 적은 행(또는 제외 행)은 재확정 대상이 아니다
        est = [u for u in (r.get("contexts_추정") or "").split() if u in set(r["ai_contexts"].split())]
        if not est:
            continue
        out.append({"faq_id": r["faq_id"], "dispute_type": r["dispute_type"], "원 질문": r["원 질문"],
                    "정답(소비자원 답변)": r["정답(소비자원 답변)"], "인용(원문)": r["인용(원문)"],
                    "현재 정답": r["ai_contexts"], "추정 단위": " ".join(est),
                    "추정 단위 원문": "\n".join(f"[{u}] {texts.get(u, '(코퍼스에 없음)')}" for u in est),
                    "추정 대상 조의 전체 항(고를 때 참고)": r.get("추정 대상 조의 전체 항(고를 때 참고)", ""),
                    "저자 확정 contexts": "", "메모": ""})
    saved = write_rows(Path(args.out), out, COLS)
    print(f"재확정 대상 {len(out)}행 (전체 {len(rows)}행 중 contexts 빈칸 승인 + 추정 단위 포함) → {saved}")
    return 0


def cmd_apply(args) -> int:
    sheet = {r["faq_id"]: r for r in read_rows(Path(args.sheet))}
    rows = read_rows(Path(args.review))
    cols = list(rows[0].keys())
    valid = set(unit_texts())
    changed, same, blank, errors = [], [], [], []
    for r in rows:
        s = sheet.get(r["faq_id"])
        if not s:
            continue
        fixed = s["저자 확정 contexts"].split()
        if not fixed:
            blank.append(r["faq_id"])
            continue
        bad = [u for u in fixed if u not in valid]
        if bad:
            errors.append(f"{r['faq_id']}: 코퍼스에 없는 unit_id {bad}")
            continue
        r["contexts"] = " ".join(fixed)
        if s["메모"].strip():
            r["메모"] = (r["메모"] + " / " if r["메모"].strip() else "") + f"재확정(11-17, 저자): {s["메모"].strip()}"
        (same if set(fixed) == set(s["현재 정답"].split()) else changed).append(r["faq_id"])
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    if not args.dry_run:
        saved = write_rows(Path(args.review), rows, cols)
        print(f"저장: {saved}")
    print(f"반영 {len(changed) + len(same)}행 (현재 정답과 같음 {len(same)}, 바뀜 {len(changed)}: {changed}), 아직 빈칸 {len(blank)}")
    print("다음: python analyze/build_heldout.py --review data/v2/final_review.csv --out data/v2/questions_final.jsonl --source faq_final")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--review", default=str(REVIEW))
    m.add_argument("--out", default=str(SHEET))
    a = sub.add_parser("apply")
    a.add_argument("--review", default=str(REVIEW))
    a.add_argument("--sheet", default=str(SHEET))
    a.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    return cmd_make(args) if args.cmd == "make" else cmd_apply(args)


if __name__ == "__main__":
    raise SystemExit(main())
