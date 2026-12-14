#!/usr/bin/env python3
"""공개 판정 CSV(results/paper/verdicts_{B,C2}.csv) 만들기와 읽기 (12-13 리뷰 반영). 모델 호출 없음.

    python analyze/verdicts_io.py export        # 저장된 판정본 → verdicts_B.csv · verdicts_C2.csv

열: set, run, qid, point_id, core(1 = 핵심, 0 = 부수), verdict — 요점표 상태가 '채점'인 요점만. 본문(요점 문장·답변·판정 이유)은 넣지 않는다.
읽기: use_csv(디렉터리)를 부르면 grade()·points()가 판정본·요점표 대신 이 CSV에서 같은 모양의 자료를 만든다.
  - points(): 핵심 여부만 있는 요점 목록(상태는 모두 '채점') — score_points_v3.metrics가 그대로 돈다.
  - grade(): items[qid]['final']['points'][pid]['verdict']와 summary.correct_content_no_type(판정만으로 계산 — grade_v3.summarize와 같은 정의).
    summary.correct_full_no_type(명시 근거 전부 인용)과 code.cited는 인용 ID가 필요해 CSV에 없다 → None.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
OUT = ROOT / "results" / "v2"
PAPER = ROOT / "results" / "paper"
JUDGES = ["B", "C2"]
# 공개하는 실행: 논문 표·강건성 분석·B 대 C2 비교에 쓰는 것
RUNS = {"dev": ["v18_noretrieval_dev", "v20_cand_m5o_r1_dev", "v20_cand_m5o_r2_dev", "v21_o1_r1_dev", "v21_o1_r2_dev", "v21_o2_r1_dev", "v21_o2_r2_dev"],
        "final": [f"{t}_r{r}" for t in ("fin1_noret", "fin2_noroute61", "fin3_b1_61", "fin4_fill61", "fin5_v2final", "fin6_v1") for r in (1, 2)] + ["fin_o1_r1", "fin_o2_r1"],
        "cases": ["cas1_noret_r1", "cas5_v2final_r1", "cas6_v1_r1"]}

_CSV: dict | None = None  # judge -> {(run): {qid: {pid: verdict}}}, 그리고 set별 요점 목록


def use_csv(d: str | Path) -> None:
    global _CSV
    d = Path(d)
    if not d.is_absolute():
        d = ROOT / d
    _CSV = {"g": {}, "p": {}}
    for j in JUDGES:
        f = d / f"verdicts_{j}.csv"
        if not f.exists():
            continue
        g = defaultdict(lambda: defaultdict(dict))
        with f.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                g[r["run"]][r["qid"]][r["point_id"]] = r["verdict"]
                _CSV["p"].setdefault(r["set"], {}).setdefault(r["qid"], {})[r["point_id"]] = r["core"] == "1"
        _CSV["g"][j] = g


def csv_mode() -> bool:
    return _CSV is not None


def points(s: str):
    """(P, Q) — 요점표 고정본 또는 공개 CSV."""
    if _CSV is None:
        from grade_v3_code import load_points
        return load_points(s)
    P = {q: [{"point_id": pid, "상태": "채점", "중요도": "핵심" if c else "부수"} for pid, c in sorted(ps.items())] for q, ps in _CSV["p"][s].items()}
    return P, {q: {"qid": q} for q in P}


def grade(tag: str, j: str):
    """판정본 items 또는 None."""
    if _CSV is None:
        p = OUT / f"grade_v3_{tag}_{j}_v3p3.json"
        return json.loads(p.read_text(encoding="utf-8"))["items"] if p.exists() else None
    g = _CSV["g"].get(j, {}).get(tag)
    if not g:
        return None
    items = {}
    for q, vs in g.items():
        core = [pid for pid in vs if _core(q, pid)]
        items[q] = {"final": {"points": {pid: {"verdict": v} for pid, v in vs.items()}},
                    "summary": {"correct_content_no_type": bool(core) and all(vs[p] == "일치" for p in core) and not any(v == "모순" for v in vs.values()),
                                "correct_full_no_type": None},
                    "code": {"cited": None}}
    return items


def _core(q, pid):
    for s in _CSV["p"].values():
        if q in s and pid in s[q]:
            return s[q][pid]
    return False


def export() -> int:
    from grade_v3_code import load_points
    for j in JUDGES:
        rows = []
        for s, runs in RUNS.items():
            P, _ = load_points(s)
            for tag in runs:
                p = OUT / f"grade_v3_{tag}_{j}_v3p3.json"
                if not p.exists():
                    continue
                G = json.loads(p.read_text(encoding="utf-8"))["items"]
                for q in sorted(P):
                    for pt in P[q]:
                        if pt["상태"] != "채점":
                            continue
                        rows.append({"set": s, "run": tag, "qid": q, "point_id": pt["point_id"], "core": int(pt["중요도"] == "핵심"),
                                     "verdict": G[q]["final"]["points"][pt["point_id"]]["verdict"]})
        with (PAPER / f"verdicts_{j}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["set", "run", "qid", "point_id", "core", "verdict"])
            w.writeheader()
            w.writerows(rows)
        print(f"verdicts_{j}.csv: {len(rows)}행, 실행 {len({r['run'] for r in rows})}개")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        sys.exit(export())
    sys.exit(__doc__)
