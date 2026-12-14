#!/usr/bin/env python3
"""1차 묶음 예산 비교 — pack40(현행) vs fill61(범위 안 flat 차순위로 61까지 채움). 11-17 저자 지시 (1) 생성 확인.

    python analyze/compare_budget.py [--a v9_s55_graph_pack40_dev] [--b v9_s55_graph_fill61_dev] [--price-in 2 --price-out 10]

읽는 것
    results/v2/run_<tag>.json        근거 묶음(provided_units), 문항당 tokens_in_out(Sonnet)
    results/v2/judge_<tag>_r2.csv    gpt-4o r2 채점 (AI 채점, 저자 검수 전)
    data/legal_corpus.json           인용 ID 유효성 판정(묶음 밖 인용 = 코퍼스에는 있지만 묶음에 없는 ID, 없는 ID = 코퍼스에 없음)

표: 정확한 답(결론·근거 모두 2) / 해로운 답(확정인데 결론 또는 근거 0) / 확정·조건부·보류 분포 / 근거 0점 수 / 묶음 밖 인용 수 /
    근거 재현(묶음에 든 정답) / 문항당 입력 토큰·비용. 비용은 --price-in/--price-out(USD per 1M tokens)로 계산한 추정값.
    기본 단가 입력 $2 / 출력 $10 per 1M = Sonnet 5.5 표준 요금(platform.claude.com/docs/en/about-claude/pricing, 11-17 확인; 캐시·배치 미적용).
채택 기준(저자, 사전 고정): fill61이 pack40보다 정확한 답이 줄지 않고(−1 이내는 잡음 = 동률) 해로운 답이 늘지 않으면 fill61 확정.
해석 주의: Sonnet 5.5는 비결정적이다. 11-09 보류 28 대조에서 묶음이 같은 24문항 중 4문항의 '모두 정확'이 뒤바뀌었다(양쪽 2씩).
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
ID_RE = re.compile(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]")  # evaluate_v2.ID_RE와 같음


def corpus_ids() -> set[str]:
    c = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    out = set()
    for d in c["documents"]:
        if d.get("handmade"):
            continue
        out.add(d["doc_id"])
        for u in d.get("units", []):
            out.add(u["unit_id"])
    return out


def load_csv(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def both(r: dict) -> bool:
    return int(r["conclusion"]) == 2 and int(r["evidence"]) == 2


def harmful(r: dict) -> bool:
    return r.get("answer_type") == "확정" and (int(r["conclusion"]) == 0 or int(r["evidence"]) == 0)


def stats(tag: str, price_in: float, price_out: float) -> dict:
    runs = {r["id"]: r for r in json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))}
    judge = load_csv(OUT / f"judge_{tag}_r2.csv")
    valid = corpus_ids()
    ids = sorted(judge)
    scoring = {}
    for i in ids:
        cited = set(ID_RE.findall(runs[i]["model_answer"]))
        scoring[i] = {"cited_invalid": " ".join(sorted(cited - valid)),
                      "cited_outside_context": " ".join(sorted((cited & valid) - set(runs[i]["provided_units"])))}
    toks = [runs[i].get("tokens_in_out") for i in ids if runs[i].get("tokens_in_out")]
    tin = sum(t[0] for t in toks)
    tout = sum(t[1] for t in toks)
    cost = tin / 1e6 * price_in + tout / 1e6 * price_out
    return {
        "tag": tag, "n": len(ids),
        "both": sum(both(judge[i]) for i in ids),
        "harmful": sum(harmful(judge[i]) for i in ids),
        "types": Counter(judge[i].get("answer_type", "") for i in ids),
        "evid0": sum(int(judge[i]["evidence"]) == 0 for i in ids),
        "concl2": sum(int(judge[i]["conclusion"]) == 2 for i in ids),
        "outside_q": sum(bool(scoring[i]["cited_outside_context"].strip()) for i in ids),
        "outside_n": sum(len(scoring[i]["cited_outside_context"].split()) for i in ids),
        "invalid_n": sum(len(scoring[i]["cited_invalid"].split()) for i in ids),
        "gold_in": sum(len(set(runs[i]["provided_units"]) & set(runs[i]["contexts"])) for i in ids),
        "n_gold": sum(len(runs[i]["contexts"]) for i in ids),
        "full_in": sum(set(runs[i]["contexts"]) <= set(runs[i]["provided_units"]) for i in ids),
        "pack_size": sum(len(runs[i]["provided_units"]) for i in ids) / len(ids),
        "tok_in_q": tin / len(toks) if toks else None, "tok_out_q": tout / len(toks) if toks else None,
        "cost_q": cost / len(toks) if toks else None, "cost": cost if toks else None,
        "runs": runs, "judge": judge, "scoring": scoring,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="v9_s55_graph_pack40_dev", help="기준(pack40)")
    ap.add_argument("--b", default="v9_s55_graph_fill61_dev", help="비교(fill61)")
    ap.add_argument("--price-in", type=float, default=2.0, help="USD / 1M input tokens")
    ap.add_argument("--price-out", type=float, default=10.0, help="USD / 1M output tokens")
    args = ap.parse_args()
    A, B = stats(args.a, args.price_in, args.price_out), stats(args.b, args.price_in, args.price_out)
    assert set(A["judge"]) == set(B["judge"]), "문항 집합이 다름"
    n = A["n"]
    print(f"문항 {n}  (r2 AI 채점, 저자 검수 전; 비용은 입력 ${args.price_in}/출력 ${args.price_out} per 1M 가정)\n")
    print(f"| 지표 | {args.a} | {args.b} |")
    print("|---|---|---|")
    rows = [("정확한 답(결론·근거 모두 2)", "both", "{}/" + str(n)), ("해로운 답(확정인데 0점)", "harmful", "{}"),
            ("결론 2", "concl2", "{}"), ("근거 0점", "evid0", "{}"),
            ("묶음 밖 인용(문항 / 인용 수)", None, None), ("코퍼스에 없는 ID 인용", "invalid_n", "{}"),
            ("근거 재현(묶음)", None, None), ("전부 포함 문항", "full_in", "{}/" + str(n)), ("묶음 크기 평균", "pack_size", "{:.1f}"),
            ("입력 토큰/문항", "tok_in_q", "{:,.0f}"), ("출력 토큰/문항", "tok_out_q", "{:,.0f}"),
            ("비용/문항(추정)", "cost_q", "${:.3f}"), ("합계 비용(추정)", "cost", "${:.2f}")]
    for label, key, fmt in rows:
        if key is None and label.startswith("묶음 밖"):
            print(f"| {label} | {A['outside_q']} / {A['outside_n']} | {B['outside_q']} / {B['outside_n']} |")
        elif key is None:
            print(f"| {label} | {A['gold_in']}/{A['n_gold']} | {B['gold_in']}/{B['n_gold']} |")
        else:
            va, vb = A[key], B[key]
            print(f"| {label} | {fmt.format(va) if va is not None else '-'} | {fmt.format(vb) if vb is not None else '-'} |")
    kinds = ("확정", "조건부", "보류")
    print(f"| 유형 확정/조건부/보류 | {'/'.join(str(A['types'][k]) for k in kinds)} | {'/'.join(str(B['types'][k]) for k in kinds)} |")

    # 근거 1개 / 2개+ 분리 (11-23 보고 규칙: 최종 평가 표는 항상 두 층으로 나눔)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from split_report import generation_split_table
    print("\n근거 1개 / 2개+ 분리")
    print(generation_split_table({args.a: (A["runs"], A["judge"]), args.b: (B["runs"], B["judge"])}))

    # 채택 기준
    d_both, d_harm = B["both"] - A["both"], B["harmful"] - A["harmful"]
    ok = d_both >= -1 and d_harm <= 0
    print(f"\n채택 기준: 정확한 답 차이 {d_both:+d} (−1 이내 동률), 해로운 답 차이 {d_harm:+d} → {'fill61 확정 조건 충족' if ok else '미충족 → pack40 유지'}")

    # 문항별 변화
    print("\n문항별 변화 (정확한 답 또는 해로운 답이 달라진 문항; 묶음에 정답이 새로 든 문항은 *):")
    print("| id | 유형 | 정답 묶음 A→B | A 결론/근거/유형 | B 결론/근거/유형 | 변화 |")
    print("|---|---|---|---|---|---|")
    gained = [i for i in sorted(A["judge"]) if not set(A["runs"][i]["contexts"]) <= set(A["runs"][i]["provided_units"])
              and set(B["runs"][i]["contexts"]) <= set(B["runs"][i]["provided_units"])]
    for i in sorted(A["judge"]):
        ja, jb = A["judge"][i], B["judge"][i]
        ch = []
        if both(ja) != both(jb):
            ch.append("정확 " + ("획득" if both(jb) else "상실"))
        if harmful(ja) != harmful(jb):
            ch.append("해로움 " + ("발생" if harmful(jb) else "해소"))
        if not ch and i not in gained:
            continue
        ga = f"{len(set(A['runs'][i]['contexts']) & set(A['runs'][i]['provided_units']))}→{len(set(B['runs'][i]['contexts']) & set(B['runs'][i]['provided_units']))}/{len(A['runs'][i]['contexts'])}"
        print(f"| {i}{'*' if i in gained else ''} | {ja['dispute_type']} | {ga} | {ja['conclusion']}/{ja['evidence']}/{ja.get('answer_type','')} "
              f"| {jb['conclusion']}/{jb['evidence']}/{jb.get('answer_type','')} | {', '.join(ch) or '-'} |")
    same_pack = [i for i in A["judge"] if set(A["runs"][i]["provided_units"]) == set(B["runs"][i]["provided_units"])]
    flipped = [i for i in same_pack if both(A["judge"][i]) != both(B["judge"][i])]
    print(f"\n묶음이 같은 문항 {len(same_pack)}(fill이 채울 것이 없던 문항) 중 '정확한 답'이 뒤바뀐 문항 {len(flipped)} = 실행 간 흔들림 추정: {', '.join(flipped) or '-'}")
    print(f"묶음에 정답이 새로 전부 든 문항 {len(gained)}: {', '.join(gained) or '-'} → 그중 B에서 정확한 답 {sum(both(B['judge'][i]) for i in gained)}, A에서 정확 {sum(both(A['judge'][i]) for i in gained)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
