#!/usr/bin/env python3
"""부정 적용 단정 문장 찾기 (12-05, 2단계 후보 (A)의 대상 판별 — 규칙은 docs/final_candidates.md에 고정).

    python analyze/neg_assert.py --runs v20_cand_m5o_r1_dev,v20_cand_m5o_r2_dev

문장 = 줄바꿈 또는 문장 끝 부호(. ? !) 뒤 공백에서 자른 조각.
단정 문장 = NEG 꼴이 있고, 같은 문장에 HEDGE 꼴('수 있다·보입니다·어려울·여지')이 없는 문장.
조항 ID가 없는 문장 = 그 문장 안에 ID 꼴(영문 약어-숫자…, 예: ecom-17-2-1, stdr-item-04-11-r27)이 하나도 없는 문장.
(A)의 대상 = ID 없는 단정 문장이 하나라도 있는 답변.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEG = re.compile(r"적용할\s*수\s*없|적용될\s*수\s*없|적용되지\s*않|적용하지\s*않|해당하지\s*않|해당되지\s*않")
HEDGE = re.compile(r"수\s*있(?:다|습니다|어|으며|고|는|을)|보입니다|어려울|여지")
ID = re.compile(r"\b[a-z]+-[0-9a-z][0-9a-z_]*(?:-[0-9a-z_]+)*\b")
SPLIT = re.compile(r"\n+|(?<=[.?!])\s+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SPLIT.split(text or "") if s.strip()]


def flagged(text: str) -> list[str]:
    """ID 없는 부정 적용 단정 문장들(나온 순서)."""
    out = []
    for s in sentences(text):
        if NEG.search(s) and not HEDGE.search(s) and not any("-" in m and re.search(r"\d", m) for m in ID.findall(s)):
            out.append(s)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    for tag in a.runs.split(","):
        run = json.loads((ROOT / "results" / "v2" / f"run_{tag}.json").read_text(encoding="utf-8"))
        hits = {r["id"]: flagged(r["model_answer"]) for r in run}
        hits = {k: v for k, v in hits.items() if v}
        print(f"{tag}: 대상 답변 {len(hits)}/{len(run)}, 문장 {sum(map(len, hits.values()))}개 — {sorted(hits)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
