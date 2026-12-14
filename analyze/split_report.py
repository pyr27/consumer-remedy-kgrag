#!/usr/bin/env python3
"""근거 1개 문항 / 근거 2개 이상 문항 분리 보고 (11-23, 교수님 피드백: 기여 ①·② 구성).

    python analyze/split_report.py retrieval            # 기존 검색 CSV(새 호출 없음)를 두 층으로 나눠 출력
    from analyze.split_report import split_ids, SPLITS   # 다른 비교 스크립트에서 같은 기준으로 나눌 때

기준: 문항의 정답 근거(contexts) 수. 1개 = 단일 근거, 2개 이상 = 다중 근거.
기여 ① 적용 법령 판별(라우팅)은 범위 없는 flat → 범위 안 flat(B1)에서, 기여 ② 그래프 구조는 같은 예산의 B1 → graph에서 본다.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = (("근거 1개", lambda n: n == 1), ("근거 2개+", lambda n: n >= 2))


def split_ids(n_gold: dict[str, int]) -> list[tuple[str, list[str]]]:
    """{id: 정답 근거 수} → [(층 이름, [id...]), ...] (전체는 넣지 않음)."""
    return [(name, sorted(i for i, n in n_gold.items() if f(n))) for name, f in SPLITS]


def generation_split_table(cols: dict[str, tuple[dict, dict]]) -> str:
    """생성 결과 분리 표. cols = {조건 이름: (runs {id: run 레코드}, judge {id: r2 채점 행})}.
    행 = 층(전체 / 근거 1개 / 근거 2개+) × 지표(정확한 답 / 해로운 답 / 정답 전부 묶음에 있음)."""
    first_runs = next(iter(cols.values()))[0]
    ids_all = sorted(next(iter(cols.values()))[1])
    n_by = {i: len(first_runs[i]["contexts"]) for i in ids_all}
    groups = [("전체", ids_all)] + split_ids(n_by)

    def both(j):
        return int(j["conclusion"]) == 2 and int(j["evidence"]) == 2

    def harmful(j):
        return j.get("answer_type") == "확정" and (int(j["conclusion"]) == 0 or int(j["evidence"]) == 0)

    out = ["| 층 | 지표 | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for g, ids in groups:
        for label, fn in (("정확한 답", lambda r, j: both(j)), ("해로운 답", lambda r, j: harmful(j)),
                          ("정답 전부 묶음에 있음", lambda r, j: set(r["contexts"]) <= set(r.get("provided_units") or []))):
            cells = [f"{sum(fn(runs[i], judge[i]) for i in ids)}/{len(ids)}" for runs, judge in cols.values()]
            out.append(f"| {g} ({len(ids)}) | {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def retrieval() -> int:
    # (파일, 조건 열 접두사, 표시 이름)
    plan = [("retrieval_llm_v8_baselines_{s}.csv", [("flat_sized", "범위 없는 flat(묶음과 같은 크기)"),
                                                     ("b1_flat40", "B1 범위 안 flat 40"),
                                                     ("pack_rw_art", "graph pack40")]),
            ("retrieval_budget_{s}.csv", [("b1_61", "B1 범위 안 flat 61"), ("fill61", "graph fill61")])]
    for s, label in (("dev", "개발 42"), ("heldout", "보류 28")):
        print(f"\n### {label} — 검색만, 근거 재현(맞힌 근거/정답 근거) · 전부 포함(문항)")
        rows_all = {}
        for fname, conds in plan:
            # 보류 세트는 11-29 정답 수정(kca_0362에 std-1012000-11 추가) 뒤 다시 잰 파일을 쓴다. 수정 전 파일은 그대로 보존.
            fn = fname.format(s=s)
            # 개발 세트는 11-30 정답 수정 2차(kca_0503·0970·0983·1070 명시 근거 교체) 뒤 다시 잰 파일을 쓴다.
            fn = {"retrieval_llm_v8_baselines_heldout.csv": "retrieval_llm_llm_v8_baselines_heldout_g1129.csv",
                  "retrieval_budget_heldout.csv": "retrieval_budget_heldout_g1129.csv",
                  "retrieval_llm_v8_baselines_dev.csv": "retrieval_llm_llm_v8_baselines_dev_g1130.csv",
                  "retrieval_budget_dev.csv": "retrieval_budget_dev_g1130.csv"}[fn]
            rows = _read(ROOT / "results" / "kg" / fn)
            for c, name in conds:
                rows_all[name] = (rows, c)
        any_rows = next(iter(rows_all.values()))[0]
        n_by = {r["id"]: int(r["n_gold"]) for r in any_rows}
        groups = [("전체", sorted(n_by))] + split_ids(n_by)
        print("| 조건 | " + " | ".join(f"{g} ({len(ids)}문항) 재현 · 전부" for g, ids in groups) + " |")
        print("|---|" + "---|" * len(groups))
        for name, (rows, c) in rows_all.items():
            by = {r["id"]: r for r in rows}
            cells = []
            for g, ids in groups:
                hit = sum(int(by[i][f"{c}_hit"]) for i in ids)
                n = sum(n_by[i] for i in ids)
                full = sum(int(by[i][f"{c}_hit"]) == n_by[i] for i in ids)
                cells.append(f"{hit}/{n} · {full}/{len(ids)}")
            print(f"| {name} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "retrieval":
        raise SystemExit(retrieval())
    print(__doc__)
