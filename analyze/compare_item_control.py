#!/usr/bin/env python3
"""품목 판별 유무 대조: 같은 코드·같은 모델로 품목 라우팅만 끈 실행과 켠 실행을 문항별로 비교한다.

    python analyze/compare_item_control.py [--item v6_s55_graph_item] [--noitem v6_s55_graph_noitem]

읽는 것
    results/v2/run_<tag>.json            근거 묶음(provided_units)
    results/v2/judge_<tag>_r2.csv        gpt-4o r2 채점 (AI 채점)
    data/v2/scores_heldout_v6_author.csv 품목 켠 실행의 저자 검수 점수 (있으면 함께 표시)

해석 주의
    - Sonnet 5.5는 비결정적이다. 근거 묶음 구성이 같은 문항에서 점수가 달라진 수 = 실행 간 흔들림의 크기.
    - 묶음 비교는 순서를 무시한다. 질문 임베딩이 호출마다 미세하게 달라 같은 구성이어도 순서가 바뀌고(11-09: 28문항 중 15문항),
      순위 경계에서 1~2개가 바뀌기도 한다(2문항). 품목 판별의 영향은 분쟁해결기준(std·stdg) 단위가 바뀐 문항에서만 본다.
    - 품목을 끈 쪽은 AI 채점뿐이다(저자 검수 전).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "v2"
sys.path.insert(0, str(ROOT / "analyze"))
from gold_equiv import load_equiv  # noqa: E402


def load_judge(tag: str) -> dict[str, dict]:
    with (OUT / f"judge_{tag}_r2.csv").open(encoding="utf-8-sig") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def both(r: dict) -> bool:
    return int(r["conclusion"]) == 2 and int(r["evidence"]) == 2


def harmful(r: dict) -> bool:
    return r.get("answer_type") == "확정" and (int(r["conclusion"]) == 0 or int(r["evidence"]) == 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", default="v6_s55_graph_item")
    ap.add_argument("--noitem", default="v6_s55_graph_noitem")
    args = ap.parse_args()
    runs = {t: {r["id"]: r for r in json.loads((OUT / f"run_{t}.json").read_text(encoding="utf-8"))}
            for t in (args.item, args.noitem)}
    j_item, j_no = load_judge(args.item), load_judge(args.noitem)
    equiv = load_equiv()
    author = {}
    ap_path = ROOT / "data" / "v2" / "scores_heldout_v6_author.csv"
    if ap_path.exists():
        with ap_path.open(encoding="utf-8-sig") as f:
            author = {r["id"]: r for r in csv.DictReader(f)}

    ids = sorted(runs[args.item])
    units = lambda t, i: set(runs[t][i]["provided_units"])  # noqa: E731
    delta = {i: units(args.item, i) ^ units(args.noitem, i) for i in ids}
    item_q = [i for i in ids if any(u.split("-")[0] in ("std", "stdg") for u in delta[i])]
    jitter = [i for i in ids if delta[i] and i not in item_q]
    same = [i for i in ids if i not in item_q]

    for name, j in (("품목 켬 (AI 채점)", j_item), ("품목 끔 (AI 채점)", j_no)):
        print(f"{name:18} 결론2 {sum(int(j[i]['conclusion']) == 2 for i in ids):>2}  모두 정확 {sum(both(j[i]) for i in ids):>2}  "
              f"해로운 답 {sum(harmful(j[i]) for i in ids)}  보류 {sum(j[i].get('answer_type') == '보류' for i in ids)}")
    if author:
        print(f"{'품목 켬 (저자 검수)':18} 결론2 {sum(int(author[i]['conclusion']) == 2 for i in ids):>2}  "
              f"모두 정확 {sum(author[i]['both_correct'] == 'True' for i in ids):>2}")
    print(f"해로운 답: 켬 {[i for i in ids if harmful(j_item[i])]} / 끔 {[i for i in ids if harmful(j_no[i])]}")

    print(f"\n근거 묶음 구성이 같은 문항 {len(same)}개 (순위 경계에서 1~2개만 바뀐 {len(jitter)}개 포함: {jitter})")
    print("  — 여기서의 차이는 생성·채점의 실행 간 흔들림이다")
    moved = [i for i in same if (j_item[i]["conclusion"], j_item[i]["evidence"]) != (j_no[i]["conclusion"], j_no[i]["evidence"])]
    print(f"  점수가 달라진 문항 {len(moved)}개, '모두 정확' 여부가 달라진 문항 "
          f"{sum(both(j_item[i]) != both(j_no[i]) for i in same)}개 "
          f"(켬에서만 정확 {sum(both(j_item[i]) and not both(j_no[i]) for i in same)}, "
          f"끔에서만 정확 {sum(both(j_no[i]) and not both(j_item[i]) for i in same)})")
    print(f"  같은 문항들의 모두 정확: 켬 {sum(both(j_item[i]) for i in same)} / 끔 {sum(both(j_no[i]) for i in same)}")
    for i in moved:
        print(f"    {i}: 켬 {j_item[i]['conclusion']}/{j_item[i]['evidence']} → 끔 {j_no[i]['conclusion']}/{j_no[i]['evidence']}")

    print(f"\n분쟁해결기준 단위가 달라진 문항 {len(item_q)}개 — 품목 판별의 영향")
    for i in item_q:
        gold = set(runs[args.item][i]["contexts"])

        def hit(t: str) -> str:
            p = units(t, i)
            return f"{len(gold & p)}(동등 인정 {sum(g in p or bool(equiv.get(g, set()) & p) for g in gold)})"
        a = f" (저자 {author[i]['conclusion']}/{author[i]['evidence']})" if i in author else ""
        print(f"  {i} 정답 근거 {len(gold)}개 중 묶음에 켬 {hit(args.item)} / 끔 {hit(args.noitem)}"
              f" | 점수 켬 {j_item[i]['conclusion']}/{j_item[i]['evidence']}{a} → 끔 {j_no[i]['conclusion']}/{j_no[i]['evidence']}"
              f" | 묶음 크기 {len(units(args.item, i))} / {len(units(args.noitem, i))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
