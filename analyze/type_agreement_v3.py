#!/usr/bin/env python3
"""저자가 채운 결론 유형 검증 시트를 형식 검사하고, 저장된 판정 B(v3p3)의 유형 판정과 비교한다 (12-03). LLM 호출 없음.

    python analyze/type_agreement_v3.py [--sheet human_v3_type_check.csv] [--suffix _v3p3] [--out docs/type_check_diff_1203.md]

시트의 20문항은 채점 프롬프트 조정에 쓰지 않은 개발 문항이다(표본 정보 human_v3_type_check_sample.json).
B의 유형은 그 실행의 저장 판정본(results/v2/grade_v3_<run>_B<suffix>.json)에서 읽는다 — 새로 부르지 않는다.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from agreement_v3 import kappa  # noqa: E402
from grade_v3_code import load_points  # noqa: E402

V2 = ROOT / "data" / "v2"
TCOL = "답변 결론 유형(확정/조건부/보류)"
TYPES = ("확정", "조건부", "보류")


def head(answer: str, n: int = 2) -> str:
    """답변 첫머리의 결론 문장(제목 줄·굵은 표시를 걷어 낸 앞 n문장)."""
    t = re.sub(r"^#+ .*$", "", answer, flags=re.M).replace("**", "")
    t = re.sub(r"\s+", " ", t).strip()
    s = re.split(r"(?<=[.다요]\.)\s|(?<=니다\.)\s", t)
    return " ".join(s[:n])[:260]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="human_v3_type_check.csv")
    ap.add_argument("--suffix", default="_v3p3")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    meta = json.loads((V2 / "human_v3_type_check_sample.json").read_text(encoding="utf-8"))
    with (V2 / a.sheet).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    run = {r["id"]: r for r in json.loads((ROOT / "results" / "v2" / f"run_{meta['run']}.json").read_text(encoding="utf-8"))}
    G = json.loads((ROOT / "results" / "v2" / f"grade_v3_{meta['run']}_B{a.suffix}.json").read_text(encoding="utf-8"))
    _, Q = load_points("dev")

    # 형식 검사
    err = []
    if [r["qid"] for r in rows] != meta["ids"]:
        err.append(f"문항 목록·순서가 표본과 다름: {sorted(set(meta['ids']) ^ {r['qid'] for r in rows})}")
    for r in rows:
        v = r[TCOL].strip()
        if v not in TYPES:
            err.append(f"{r['qid']}: 유형 칸 값이 '{v}' (확정/조건부/보류 중 하나여야 함)")
        if r["qid"] in run and re.sub(r"\s+", "", r["답변(시스템)"]) != re.sub(r"\s+", "", run[r["qid"]]["model_answer"]):
            err.append(f"{r['qid']}: 시트의 답변 글이 저장 답변과 다름")
        extra = {k: x for k, x in r.items() if k not in ("번호", "qid", "질문", "답변(시스템)", TCOL, "메모") and (x or "").strip()}
        if extra:
            err.append(f"{r['qid']}: 이름 없는 칸에 값이 있음 {extra}")
    out = [f"형식 검사: {len(rows)}행, 오류 {len(err)}" + ("" if not err else "\n  " + "\n  ".join(err))]
    if err:
        print("\n".join(out))
        return 1

    pairs = [(r[TCOL].strip(), G["items"][r["qid"]]["final"]["answer_type"]) for r in rows]
    n = len(pairs)
    out.append(f"\n실행 {meta['run']}, 판정 B {G['meta']['prompt_version']}(저장 판정본, 새 호출 없음), 사람 = 저자")
    out.append(f"결론 유형 일치 {sum(x == y for x, y in pairs)}/{n}, κ {kappa(pairs):.2f}")
    out.append("\n| 사람 \\ B | 확정 | 조건부 | 보류 | 합 |\n|---|---|---|---|---|")
    c = Counter(pairs)
    for h in TYPES:
        out.append(f"| {h} | " + " | ".join(str(c[(h, b)]) for b in TYPES) + f" | {sum(c[(h, b)] for b in TYPES)} |")
    out.append("| 합 | " + " | ".join(str(sum(c[(h, b)] for h in TYPES)) for b in TYPES) + f" | {n} |")
    gold = [Q[r["qid"]]["정답 결론 유형"] for r in rows]
    out.append(f"\n정답 결론 유형(옛 정의)과 일치: 사람 {sum(p[0] == g for p, g in zip(pairs, gold))}/{n}, B {sum(p[1] == g for p, g in zip(pairs, gold))}/{n}")
    conf = [(p, g) for p, g in zip(pairs, gold) if g == "확정"]
    out.append(f"정답이 확정인 {len(conf)}문항에서 답변을 조건부·보류로 본 수(회피): 사람 {sum(p[0] != '확정' for p, _ in conf)}, B {sum(p[1] != '확정' for p, _ in conf)}")
    out.append("\n어긋난 문항")
    for r, (h, b) in zip(rows, pairs):
        if h == b:
            continue
        f = G["items"][r["qid"]]["final"]
        out.append(f"\n- **{r['qid']}** 사람 {h} / B {b} (정답 유형 {Q[r['qid']]['정답 결론 유형']})" + (f" — 저자 메모: {r['메모'].strip()}" if r["메모"].strip() else ""))
        out.append(f"  - 답변 첫머리: {head(r['답변(시스템)'])}")
        out.append(f"  - B가 뽑은 핵심 결론: {f.get('core_conclusion', '')}")
        out.append(f"  - B가 든 '결론을 가르는 사실': {f.get('deciding_fact', '') or '(없음)'}")
    text = "\n".join(out)
    print(text)
    if a.out:
        (ROOT / a.out).write_text("# 결론 유형 검증 20문항 — 저자 대 판정 B (12-03)\n\n사람 판정은 저자, B 판정과 '핵심 결론'·'가르는 사실'은 AI(gemini-4-hydrogen, v3p3)가 낸 것이다.\n\n" + text + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
