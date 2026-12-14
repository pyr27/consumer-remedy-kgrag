#!/usr/bin/env python3
"""정답 동등 집합: 공공데이터 std 정답 단위 ↔ 같은 기준을 담은 고시 별표 Ⅱ(stdg-b2) 단위 (저자 검토).

std는 고시 별표 Ⅱ를 옮긴 공공데이터라 같은 기준이 두 출처에 중복되어 있다. 평가에서 그래프가 별표 쪽 기준을 가져와도
실패로 세지 않도록, 저자가 승인한 대응만 정답으로 함께 인정한다(이전 기준과 두 가지로 모두 보고).
후보: data/item_categories.csv에서 그 std 품종이 속한 품목의 별표 단위 중 글자 2-gram 포함률 상위 3개.

    python analyze/gold_equiv.py            # → data/v2/gold_equiv_review.csv (approved 열에 y)
    from gold_equiv import load_equiv       # {std 단위: {별표 단위, ...}} (approved=y만)
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "v2"
SHEET = V2 / "gold_equiv_review.csv"
QFILES = [V2 / "questions_faq.jsonl", V2 / "questions_heldout.jsonl"]
TOP = 3


def bigrams(t: str) -> set[str]:
    t = re.sub(r"[\s┃│┠┨─━┏┓┗┛┯┷┼├┤┌┐└┘┬┴·ㆍ\-,.()o]", "", t)
    return {t[i:i + 2] for i in range(len(t) - 1)}


def load_equiv() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    if SHEET.exists():
        for r in csv.DictReader(SHEET.open(encoding="utf-8-sig")):
            if r["approved"].strip().lower() == "y":
                out.setdefault(r["std_unit"], set()).add(r["b2_unit"])
    return out


def main() -> int:
    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    units = {u["unit_id"]: u for d in corpus["documents"] for u in d["units"]}
    items = list(csv.DictReader((ROOT / "data" / "item_categories.csv").open(encoding="utf-8-sig")))
    golds = sorted({u for f in QFILES for line in f.open(encoding="utf-8") if line.strip()
                    for u in json.loads(line)["contexts"] if u.startswith("std-")})
    b2 = [u for u in units.values() if u["unit_id"].startswith("stdg-b2-")]
    rows = []
    for g in golds:
        doc = g.rsplit("-", 1)[0]
        its = [r for r in items if doc in r["std_docs"].split("|")]
        labels = {lab for r in its for lab in r["b2_labels"].split(" | ")}
        q = bigrams(units[g]["text"].split("]", 1)[-1])
        cand = sorted(((len(q & bigrams(u["text"])) / max(1, len(q)), u["unit_id"]) for u in b2
                       if u.get("label", "").split(" > ")[-1] in labels), reverse=True)[:TOP]
        for n, (s, b) in enumerate(cand, 1):
            rows.append({"std_unit": g, "std_text": units[g]["text"] if n == 1 else "(위와 같음)",
                         "item_id": "|".join(r["item_id"] for r in its), "후보": n, "b2_unit": b, "score": f"{s:.2f}",
                         "b2_text": units[b]["text"], "approved": "", "memo": ""})
    keep = {}
    if SHEET.exists():
        keep = {(r["std_unit"], r["b2_unit"]): r for r in csv.DictReader(SHEET.open(encoding="utf-8-sig"))}
    for r in rows:
        old = keep.get((r["std_unit"], r["b2_unit"]))
        if old:
            r["approved"], r["memo"] = old["approved"], old["memo"]
    with SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"std 정답 단위 {len(golds)}개 × 후보 {TOP} = {len(rows)}행 → {SHEET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
