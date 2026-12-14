#!/usr/bin/env python3
"""최종 48 — 보고서(논문)용 표. 모델 호출 없음, 답변 본문은 읽지 않는다(판정본의 판정·인용 ID와 묶음만).

    python analyze/paper_tables_final.py [--judge B|C2] [--out ...]       # 기본 B(주 판정) → results/paper/paper_tables_final_B.md
    python analyze/paper_tables_final.py --verdicts results/paper          # 공개 판정 CSV만으로(표 1·내용+근거·McNemar는 인용 ID·묶음이 필요해 빠진다)

표 1 검색: 조건별 명시 근거 재현(엄격·대응)·전부 포함, 근거 1개 / 2개+ 문항 분리 (final_retrieval_report.py와 같은 셈).
표 2 생성: 조건 × 실행(1·2회)과 두 실행 평균 — 핵심 요점 일치·모순, 점수(핵심), 유형 뺀 내용, 유형 뺀 내용+근거, 근거 1개 / 2개+ 분리.
표 3 주 비교: ① (2) 범위 없는 flat 61 → (3) B1 flat 61 (라우팅 기여) ② (3) → (4) graph fill61 (그래프 기여), 덧붙여 (6) v1 → (5) v2-final.
  문항별 쌍: 유형 뺀 내용+근거의 McNemar 정확 검정(양측, 실행끼리 짝: r1–r1, r2–r2), 핵심 점수 차의 부트스트랩 95% 구간(문항 재표본 10,000회, 시드 20261204).
판정은 하나만 쓴다(--judge, 기본 B = 주 판정 gemini-4-hydrogen — 12-13 변경, 전에는 C2). B와 C2 수치는 한 표에 섞지 않는다. 모두 AI 채점.
'내용+근거'(명시 근거 전부 인용) — 12-04 채점 전 저자 결정(grader_v3.md 15절): v2 그래프 조건 (2)~(5)는 대응표(data/stdg_restore_map.csv)로
  stdg ID를 stdr ID에 대응시켜 인정하고(한 조각이 여러 복원 단위에 대응하면 그중 하나만 인용해도 인정), v1 조건 (6)은 원래 ID 그대로.
  **주 값 = 이 대응값**, 채점기 코드 검사의 엄격값은 부록용으로 함께 낸다. 채점기 코드는 바꾸지 않는다(판정본의 인용 ID로 표에서만 계산).
  예외(저자 지정): stdg-b2-246은 stdr-item-04-11-r27만(MAP_OVERRIDE).
정답 칸 'a|b'(12-04)는 둘 중 하나면 충족(analyze/gold_ids.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from gold_ids import alts, tok_hit  # noqa: E402
from score_points_v3 import W, metrics  # noqa: E402
import numpy as np  # noqa: E402
import verdicts_io as vio  # noqa: E402

OUT = ROOT / "results" / "v2"
CONDS = [("(1) 검색 없음", "fin1_noret"), ("(2) 범위 없는 flat 61", "fin2_noroute61"), ("(3) 라우팅 + flat(B1) 61", "fin3_b1_61"),
         ("(4) 라우팅 + 그래프 fill61", "fin4_fill61"), ("(5) v2-final", "fin5_v2final"), ("(6) v1 원본", "fin6_v1")]
V2_TAGS = {"fin2_noroute61", "fin3_b1_61", "fin4_fill61", "fin5_v2final"}  # 대응표를 쓰는 조건((1)은 인용 대조 없음, (6)은 v1 ID 그대로)
PAIRS = [("① 라우팅 기여", "fin2_noroute61", "fin3_b1_61"), ("② 그래프 기여", "fin3_b1_61", "fin4_fill61"), ("v1 → v2-final", "fin6_v1", "fin5_v2final")]
ORACLE = [("O1 명시 근거만", "fin_o1_r1"), ("O2 v2 묶음 + 빠진 근거", "fin_o2_r1")]  # 12-12 추가: 1회, v2 ID라 대응표 사용
MAP_OVERRIDE = {"stdg-b2-246": {"stdr-item-04-11-r27"}}  # final_retrieval_report.py와 같음


def load_gold():
    src = ROOT / "data" / "v2" / "questions_final.jsonl"
    if src.exists():
        qs = [json.loads(l) for l in src.open(encoding="utf-8") if l.strip()]
        gold = {q["id"]: list(q["contexts"]) for q in qs}
    else:  # 공개 저장소: 문항 id·정답 unit_id만 담은 목록
        with (ROOT / "data" / "eval" / "question_ids_final.csv").open(encoding="utf-8-sig") as f:
            gold = {r["id"]: r["정답 근거 unit_id"].split() for r in csv.DictReader(f)}
    new_of = defaultdict(set)
    with (ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for o in r["old_ids"].split():
                new_of[o].add(r["new_id"])
    new_of.update(MAP_OVERRIDE)
    return gold, new_of


def mapped_hit(tok: str, pool: set, new_of) -> bool:
    return any(u in pool or bool(new_of.get(u, set()) & pool) for u in alts(tok))


def retrieval_table(gold, new_of) -> list[str]:
    if vio.csv_mode():
        return ["### 표 1. 검색", "", "공개 판정 CSV 모드: 묶음(provided_units)이 공개되지 않아 표 1은 만들지 않는다.", ""]
    one = [i for i in gold if len(gold[i]) == 1]
    many = [i for i in gold if len(gold[i]) >= 2]
    tot = sum(map(len, gold.values()))
    L = [f"### 표 1. 검색 — 명시 근거 {tot}개 (근거 1개 {len(one)}문항 · 2개+ {len(many)}문항)", "",
         "| 조건 | 재현(엄격) | 재현(대응) | 전부 포함(대응) | 근거 1개 문항 전부 포함 | 근거 2개+ 문항 전부 포함 |", "|---|---|---|---|---|---|"]
    for name, tag in CONDS[1:]:
        p = OUT / f"run_{tag}_r1.json"
        if not p.exists():
            L.append(f"| {name} | 실행 없음 | | | | |")
            continue
        packs = {x["id"]: set(x["provided_units"]) for x in json.loads(p.read_text(encoding="utf-8"))}
        strict = sum(tok_hit(t, packs[i]) for i in gold for t in gold[i])
        hm = {i: [mapped_hit(t, packs[i], new_of) if tag in V2_TAGS else tok_hit(t, packs[i]) for t in gold[i]] for i in gold}
        full = {i for i in gold if all(hm[i])}
        L.append(f"| {name} | {strict}/{tot} | {sum(map(sum, hm.values()))}/{tot} | {len(full)}/{len(gold)} | {len(full & set(one))}/{len(one)} | {len(full & set(many))}/{len(many)} |")
    return L + ["", "묶음은 두 실행이 같다(final_retrieval_report.py에서 확인). 대응 = 별표 Ⅱ 조각을 담은 복원 단위가 묶음에 있으면 인정.", ""]


def gen_rows(judge, P, Q, gold, new_of):
    one = [i for i in Q if len(gold[i]) == 1]
    many = [i for i in Q if len(gold[i]) >= 2]
    rows, per = [], {}
    for name, tag in CONDS:
        for r in (1, 2):
            G = vio.grade(f"{tag}_r{r}", judge)
            if G is None:
                rows.append((name, r, None))
                continue
            m = metrics(G, P, Q)
            if m is None:
                rows.append((name, r, None))
                continue
            core = lambda L: sum(G[i]["final"]["points"][p["point_id"]]["verdict"] == "일치" for i in L for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심")
            ncore = lambda L: sum(p["상태"] == "채점" and p["중요도"] == "핵심" for i in L for p in P[i])
            full = {i: bool(G[i]["summary"]["correct_full_no_type"]) for i in Q}
            content = {i: bool(G[i]["summary"]["correct_content_no_type"]) for i in Q}
            if vio.csv_mode():  # 인용 ID가 공개 CSV에 없다
                mfull = {i: None for i in Q}
            else:
                cited = {i: set(G[i]["code"]["cited"]) for i in Q}
                mfull = {i: content[i] and all(mapped_hit(t, cited[i], new_of) if tag in V2_TAGS else tok_hit(t, cited[i]) for t in gold[i]) for i in Q}
            qscore = {}
            for i in Q:
                cp = [p for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심"]
                if cp:
                    qscore[i] = sum(W.get(G[i]["final"]["points"][p["point_id"]]["verdict"], 0.0) for p in cp) / len(cp)
            na = vio.csv_mode()
            m.update({"core1": f"{core(one)}/{ncore(one)}", "core2": f"{core(many)}/{ncore(many)}",
                      "full1": NA if na else sum(mfull[i] for i in one), "full2": NA if na else sum(mfull[i] for i in many), "mfull": NA if na else sum(mfull.values())})
            if na:
                m["내용+근거"] = NA
            rows.append((name, r, m))
            per[(tag, r)] = {"full": mfull, "score": qscore}
    return rows, per, one, many


NA = "공개 CSV에 없음"


def fmean(xs):
    xs = list(xs)
    return NA if any(isinstance(x, str) for x in xs) else format(statistics.mean(xs), ".1f")


def mcnemar(a: dict, b: dict) -> tuple[int, int, float]:
    n01 = sum(not a[i] and b[i] for i in a)
    n10 = sum(a[i] and not b[i] for i in a)
    n = n01 + n10
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p


def boot(a: dict, b: dict, seed: int = 20261204, B: int = 10000) -> tuple[float, float, float]:
    """12-13: 구간은 np.percentile(선형 보간)로. 재표본은 전과 같은 random.Random(seed) 순서(값이 거의 같게)."""
    import random
    ids = sorted(set(a) & set(b))
    d = [b[i] - a[i] for i in ids]
    rnd = random.Random(seed)
    ms = [statistics.mean(rnd.choice(d) for _ in ids) for _ in range(B)]
    return statistics.mean(d), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="B", choices=["B", "C2"])
    ap.add_argument("--out", default=None, help="기본: B → results/paper/paper_tables_final_B.md, C2 → results/v2/paper_tables_final.md")
    ap.add_argument("--verdicts", help="공개 판정 CSV 디렉터리. 주면 판정본·요점표 대신 이것만 읽는다")
    a = ap.parse_args()
    if a.verdicts:
        vio.use_csv(a.verdicts)
    if a.out is None:
        a.out = "results/paper/paper_tables_final_B.md" if a.judge == "B" else "results/v2/paper_tables_final.md"
    gold, new_of = load_gold()
    L = [f"# 최종 48 — 보고서용 표 ({'AI 채점(보조 판정 C2)' if a.judge == 'C2' else 'AI 채점(주 판정 B)'}, 각 조건 2회; 정답 근거는 12-04 수정본)", ""] + retrieval_table(gold, new_of)
    unmapped = sorted({(i, u) for i in gold for t in gold[i] for u in alts(t) if u.startswith("stdg-b2-") and u not in new_of})
    L += [f"대응표에 없는 별표 Ⅱ 정답 ID: {unmapped if unmapped else '없음'}", ""]
    try:
        P, Q = vio.points("final")
    except (SystemExit, FileNotFoundError) as e:
        L += [f"표 2·3: 요점표 고정본이 아직 없다 — {e}"]
        P = None
    if P is not None:
        rows, per, one, many = gen_rows(a.judge, P, Q, gold, new_of)
        nc = sum(p["상태"] == "채점" and p["중요도"] == "핵심" for i in Q for p in P[i])
        L += [f"### 표 2. 생성 — 핵심 요점 {nc}개, 문항 {len(Q)} (근거 1개 {len(one)} · 2개+ {len(many)})", "",
              "| 조건 | 실행 | 핵심 요점 일치 | 핵심 모순 | 점수: 핵심 | 유형 뺀 내용 | 유형 뺀 내용+근거(대응, 주 값) | 부록: 엄격 | 근거 1개: 핵심 일치 · 내용+근거(대응) | 근거 2개+: 핵심 일치 · 내용+근거(대응) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for name, r, m in rows:
            if m is None:
                L.append(f"| {name} | {r} | 채점본 없음 | | | | | | | |")
                continue
            L.append(f"| {name} | {r} | {m['핵심 일치']}/{m['핵심 요점']} | {m['핵심 모순']} | {m['점수 core']:.3f} | {m['내용']} | {'해당 없음' if name.startswith('(1)') else m['mfull']} | {'해당 없음' if name.startswith('(1)') else m['내용+근거']} | "
                     f"{m['core1']} · {m['full1']} | {m['core2']} · {m['full2']} |")
        for name, _ in CONDS:
            ms = [m for n, _, m in rows if n == name and m]
            if len(ms) == 2:
                L.append(f"| {name} | 평균 | {statistics.mean(x['핵심 일치'] for x in ms):.1f} | {statistics.mean(x['핵심 모순'] for x in ms):.1f} | "
                         f"{statistics.mean(x['점수 core'] for x in ms):.3f} | {statistics.mean(x['내용'] for x in ms):.1f} | {'해당 없음' if name.startswith('(1)') else fmean(x['mfull'] for x in ms)} | "
                         f"{'해당 없음' if name.startswith('(1)') else fmean(x['내용+근거'] for x in ms)} | | |")
        L += ["", "### 표 2b. Oracle (각 1회, 대응표 기준 — 12-12 추가)", "",
              "| 조건 | 실행 | 핵심 요점 일치 | 핵심 모순 | 점수: 핵심 | 유형 뺀 내용 | 유형 뺀 내용+근거(대응, 주 값) | 부록: 엄격 |", "|---|---|---|---|---|---|---|---|"]
        for name, tag in ORACLE:
            G = vio.grade(tag, a.judge)
            if G is None:
                L.append(f"| {name} | `{tag}` | 채점본 없음 | | | | | |")
                continue
            m = metrics(G, P, Q)
            if m is None:  # 12-13: 판정본에 빠진 문항이 있으면
                L.append(f"| {name} | `{tag}` | 판정본 불완전 | | | | | |")
                continue
            if vio.csv_mode():
                L.append(f"| {name} | `{tag}` | {m['핵심 일치']}/{m['핵심 요점']} | {m['핵심 모순']} | {m['점수 core']:.3f} | {m['내용']} | {NA} | {NA} |")
                continue
            mf = sum(bool(G[i]["summary"]["correct_content_no_type"]) and all(mapped_hit(t, set(G[i]["code"]["cited"]), new_of) for t in gold[i]) for i in Q)
            L.append(f"| {name} | `{tag}` | {m['핵심 일치']}/{m['핵심 요점']} | {m['핵심 모순']} | {m['점수 core']:.3f} | {m['내용']} | {mf} | {m['내용+근거']} |")
        L += ["", "### 표 3. 주 비교 (문항별 쌍, 실행끼리 짝)", "",
              "| 비교 | 실행 | 내용+근거(대응): 뒤 조건만 맞음 / 앞 조건만 맞음 (McNemar p) | 핵심 점수 차 평균 [95% 부트스트랩] | 근거 1개 문항 점수 차 | 근거 2개+ 문항 점수 차 |", "|---|---|---|---|---|---|"]
        for nm, x, y in PAIRS:
            for r in (1, 2):
                if (x, r) not in per or (y, r) not in per:
                    L.append(f"| {nm} | {r} | 채점본 없음 | | | |")
                    continue
                A, Bq = per[(x, r)], per[(y, r)]
                mc = f"{NA}" if vio.csv_mode() else "{} / {} (p={:.3f})".format(*mcnemar(A["full"], Bq["full"]))
                d, lo, hi = boot(A["score"], Bq["score"])
                sub = lambda ids: statistics.mean(Bq["score"][i] - A["score"][i] for i in ids if i in A["score"] and i in Bq["score"])
                L.append(f"| {nm} | {r} | {mc} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {sub(one):+.3f} | {sub(many):+.3f} |")
        L += ["", "점수 = 일치 1 / 부분 0.5 / 누락 0 / 모순 -1(가중치는 저자 값), 핵심 요점이 있는 문항만. 48문항·각 1회 채점이라 2~3문항 차이는 실행 간 흔들림과 구분되지 않는다."]
    (ROOT / a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
