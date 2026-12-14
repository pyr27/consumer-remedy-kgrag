#!/usr/bin/env python3
"""실험 2 (11-23): 근거 원문 인용 붙이기 — 현행 / A 원문 인용 / B 원문 인용 + 결론 먼저. 루프 끔(생성 1회 = run_<tag>_1st).

    python analyze/compare_prompts.py [--set dev] [--conds current,A,B]

표(근거 1개 / 2개+ 분리): 정확한 답 / 해로운 답 / 확정·조건부·보류 / 근거 0점 / 묶음 밖 인용 / 인용 문장 불일치(코드 검사) / 토큰·비용.
인용 문장 불일치: 답변의  "문장" [ID]  (또는 “문장” [ID]) 가운데, 공백을 지운 문장이 묶음 안 그 ID 본문(공백 제거)의 부분 문자열이 아니거나
                  ID가 묶음에 없는 것. 채택 기준(사전 고정): 정확한 답 현행 대비 +3 이상, 해로운 답 0 유지 → 둘 다면 많은 쪽, 같으면 A.
채점 r2 gpt-4o AI(저자 검수 전). 비용 Sonnet 5.5 입력 $2·출력 $10 per 1M 가정.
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
OUT = ROOT / "results" / "v2"
sys.path[:0] = [str(ROOT), str(ROOT / "analyze")]
from pipeline.nodes import CTX_RE, ID_RE  # noqa: E402
from split_report import split_ids  # noqa: E402

THIRTEEN = {"0503": "불필요한 유보", "0561": "불필요한 유보", "0682": "불필요한 유보", "1070": "불필요한 유보",
            "1252": "불필요한 유보", "1276": "불필요한 유보", "0187": "세부 누락", "0311": "세부 누락", "0679": "세부 누락",
            "0802": "세부 누락", "0809": "세부 누락", "0813": "세부 누락", "1177": "세부 누락"}
QUOTE_RE = re.compile(r"[\"“]([^\"”\n]{4,}?)[\"”]\s*\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]")
NAMES = {"current": "현행", "A": "A 원문 인용", "B": "B 인용+결론 먼저"}


def pack_texts(context: str) -> dict[str, str]:
    ms = list(CTX_RE.finditer(context))
    out = {}
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(context)
        block = context[m.start():end].strip()
        out[m.group(1)] = block.split("\n", 1)[1] if "\n" in block else ""
    return out


def norm(t: str) -> str:
    return re.sub(r"\s+", "", t).replace("ㆍ", "·")


def quote_check(answer: str, context: str) -> tuple[int, list[str]]:
    texts = {k: norm(v) for k, v in pack_texts(context).items()}
    qs = QUOTE_RE.findall(answer)
    bad = []
    for sent, uid in qs:
        s = norm(sent).rstrip(".")
        if uid not in texts or s not in texts[uid]:
            bad.append(f"{uid}: {sent[:40]}")
    return len(qs), bad


def both(j):
    return int(j["conclusion"]) == 2 and int(j["evidence"]) == 2


def harmful(j):
    return j.get("answer_type") == "확정" and (int(j["conclusion"]) == 0 or int(j["evidence"]) == 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev")
    ap.add_argument("--conds", default="current,A,B")
    ap.add_argument("--price-in", type=float, default=2.0)
    ap.add_argument("--price-out", type=float, default=10.0)
    args = ap.parse_args()
    conds = args.conds.split(",")
    D = {}
    for c in conds:
        tag = f"v11_s55_p{c}_{args.set}_1st"
        runs = {r["id"]: r for r in json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))}
        with (OUT / f"judge_{tag}_r2.csv").open(encoding="utf-8-sig") as f:
            judge = {r["id"]: r for r in csv.DictReader(f)}
        D[c] = (runs, judge)
    ids = sorted(D[conds[0]][1])
    n_by = {i: len(D[conds[0]][0][i]["contexts"]) for i in ids}
    groups = [("전체", ids)] + split_ids(n_by)
    print(f"{args.set} {len(ids)}문항, 묶음 고정(11-17 fill61), 루프 끔, r2 gpt-4o AI 채점(저자 검수 전)\n")
    print("| 층 | 지표 | " + " | ".join(NAMES[c] for c in conds) + " |")
    print("|---|---|" + "---|" * len(conds))
    qc = {c: {i: quote_check(D[c][0][i]["model_answer"], D[c][0][i]["context"]) for i in ids} for c in conds}
    for g, gi in groups:
        def row(label, fn):
            print(f"| {g} ({len(gi)}) | {label} | " + " | ".join(str(fn(c, gi)) for c in conds) + " |")
        row("정확한 답", lambda c, gi: f"{sum(both(D[c][1][i]) for i in gi)}/{len(gi)}")
        row("해로운 답", lambda c, gi: sum(harmful(D[c][1][i]) for i in gi))
        row("확정/조건부/보류", lambda c, gi: "/".join(str(sum(D[c][1][i].get("answer_type") == t for i in gi)) for t in ("확정", "조건부", "보류")))
        row("결론 2", lambda c, gi: sum(int(D[c][1][i]["conclusion"]) == 2 for i in gi))
        row("근거 0점", lambda c, gi: sum(int(D[c][1][i]["evidence"]) == 0 for i in gi))
        row("묶음 밖 인용(문항)", lambda c, gi: sum(bool(set(ID_RE.findall(D[c][0][i]["model_answer"])) - set(D[c][0][i]["provided_units"])) for i in gi))
        row("원문 인용 수 / 불일치", lambda c, gi: f"{sum(qc[c][i][0] for i in gi)} / {sum(len(qc[c][i][1]) for i in gi)}")
    toks = {c: [D[c][0][i].get("tokens_in_out") or [0, 0] for i in ids] for c in conds}
    print("| 전체 | 입력·출력 토큰/문항 | " + " | ".join(f"{sum(a for a, _ in toks[c]) / len(ids):,.0f} · {sum(b for _, b in toks[c]) / len(ids):,.0f}" for c in conds) + " |")
    print("| 전체 | 비용/문항(추정) | " + " | ".join(f"${sum(a / 1e6 * args.price_in + b / 1e6 * args.price_out for a, b in toks[c]) / len(ids):.3f}" for c in conds) + " |")

    print("\n정답 근거가 묶음에 다 있는데 결론 1점이던 13문항 (11-21 분류) — 조건별 결론/근거/유형")
    print("| id | 11-21 분류 | " + " | ".join(NAMES[c] for c in conds) + " |")
    print("|---|---|" + "---|" * len(conds))
    for k, lab in THIRTEEN.items():
        i = f"kca_{k}"
        cells = []
        for c in conds:
            j = D[c][1][i]
            cells.append(f"{j['conclusion']}/{j['evidence']}/{j.get('answer_type')}" + (" ✓" if both(j) else ""))
        print(f"| {i} | {lab} | " + " | ".join(cells) + " |")
    for c in conds:
        print(f"  13문항 중 정확한 답 [{NAMES[c]}]: {sum(both(D[c][1]['kca_' + k]) for k in THIRTEEN)}")

    print("\n인용 불일치 상세")
    for c in conds:
        bad = [(i, b) for i in ids for b in qc[c][i][1]]
        print(f"  [{NAMES[c]}] {len(bad)}건" + "".join(f"\n    {i} {b}" for i, b in bad[:30]))

    cur = sum(both(D["current"][1][i]) for i in ids) if "current" in D else None
    if cur is not None:
        print("\n채택 기준: 정확한 답 현행 대비 +3 이상, 해로운 답 0")
        ok = {}
        for c in conds:
            if c == "current":
                continue
            nb, nh = sum(both(D[c][1][i]) for i in ids), sum(harmful(D[c][1][i]) for i in ids)
            ok[c] = (nb - cur >= 3 and nh == 0, nb)
            print(f"  {NAMES[c]}: 정확 {nb} ({nb - cur:+d}), 해로운 {nh} → {'충족' if ok[c][0] else '미달'}")
        passed = [c for c, (o, _) in ok.items() if o]
        if not passed:
            print("  → 미달: 현행 유지")
        else:
            best = max(passed, key=lambda c: (ok[c][1], c == "A"))
            if len(passed) == 2 and ok["A"][1] == ok["B"][1]:
                best = "A"
            print(f"  → 채택: {NAMES[best]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
