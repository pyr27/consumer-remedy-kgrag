#!/usr/bin/env python3
"""최종 테스트셋(data/v2/questions_final.jsonl) 봉인 점검 (11-12, 코드 리뷰 H2).

봉인 = 6주차 최종 평가 전까지 이 문항들의 검색·답변·채점 결과를 만들지도 보지도 않는다. 점검 항목:
    1. 개발·보류 세트와 id 겹침
    2. 보류 검수 시트(heldout_review.csv)에서 저자가 제외(keep=N)한 문항이 최종 세트에 들어 있는가
       — 11-08 추출이 남은 28문항만 제외해 kca_0097·kca_0492가 다시 뽑혔다(make_heldout.py 기본 제외 집합을 검수 시트 전체로 고침)
    3. 라우팅 캐시(results/kg/route_cache.jsonl)에 최종 문항의 analyze 키(옛 키·새 키, v1~v3)가 있는가
    4. results/ 아래 파일(csv·json·jsonl·txt)에 최종 문항 id가 나오는가

    python analyze/check_seal.py
    python analyze/check_seal.py --allow kca_0097,kca_0492   # 저자가 '봉인 예외'로 명시한 문항은 위반에서 뺀다
종료 코드 1 = 위반 있음. eval_retrieval.py·evaluate_v2.py는 최종 세트를 --unseal 없이 실행하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kg"))
V2 = ROOT / "data" / "v2"


def load(name: str) -> list[dict]:
    p = V2 / name
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.exists() else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=str(V2 / "questions_final.jsonl"))
    ap.add_argument("--allow", default="", help="쉼표로 봉인 예외 문항 id (보고서에 사유를 적은 것만)")
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    allow = set(filter(None, args.allow.split(",")))
    final = [json.loads(l) for l in Path(args.final).open(encoding="utf-8") if l.strip()]
    ids = {q["id"] for q in final}
    violations: dict[str, list[str]] = defaultdict(list)

    # 1. 세트 겹침
    for name in ("questions_faq.jsonl", "questions_heldout.jsonl"):
        dup = ids & {q["id"] for q in load(name)}
        for i in sorted(dup):
            violations[i].append(f"{name}에도 있음")

    # 2. 보류 검수에서 제외된 문항
    hr = V2 / "heldout_review.csv"
    if hr.exists():
        for r in csv.DictReader(hr.open(encoding="utf-8-sig")):
            if r["faq_id"] in ids:
                violations[r["faq_id"]].append(f"보류 검수 시트에 있음 (keep={r['keep'].strip() or r['ai_keep'].strip() or '빈칸'})")

    # 3. 라우팅 캐시
    import retrieve as rt  # noqa: E402
    cache = rt._load_route_cache()
    cats = None
    try:
        from build_graph import connect  # noqa: E402
        d = connect()
        try:
            cats = rt.routing_categories(d)
        finally:
            d.close()
    except Exception as e:  # noqa: BLE001 — DB가 없으면 새 키 점검만 건너뛴다
        print(f"[안내] Neo4j 연결 불가({type(e).__name__}) → 새 형식 캐시 키 점검은 건너뜀")
    models = {rt.CHAT_MODEL, "gpt-4o-mini", "gpt-4o"}
    for q in final:
        text = f"{q.get('background', '')}\n{q['question']}".strip()
        hits = []
        for ver in ("v1", "v2", "v3"):
            for m in models:
                if rt.legacy_analyze_key(text, ver, m) in cache:
                    hits.append(f"{ver}/{m}/옛키")
                if cats is not None and rt.analyze_key(text, cats, ver, m) in cache:
                    hits.append(f"{ver}/{m}/새키")
        if hits:
            violations[q["id"]].append("라우팅 캐시: " + ", ".join(hits))

    # 4. results/ 파일
    pat = re.compile("|".join(re.escape(i) for i in sorted(ids)))
    files_by_id: dict[str, set[str]] = defaultdict(set)
    res = Path(args.results)
    if res.exists():
        for p in res.rglob("*"):
            if p.suffix.lower() not in (".csv", ".json", ".jsonl", ".txt") or p.name == "route_cache.jsonl":
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in set(pat.findall(txt)):
                files_by_id[m].add(str(p.relative_to(ROOT)))
    for i, fs in files_by_id.items():
        violations[i].append(f"결과 파일 {len(fs)}개: " + ", ".join(sorted(fs)[:5]) + (" …" if len(fs) > 5 else ""))

    print(f"최종 세트 {len(final)}문항 점검 — 위반 문항 {len(violations)}개" + (f" (예외 {sorted(allow)})" if allow else ""))
    for i in sorted(violations):
        mark = "예외" if i in allow else "위반"
        print(f"  [{mark}] {i}")
        for v in violations[i]:
            print(f"      - {v}")
    bad = set(violations) - allow
    if not bad:
        print("봉인 유지: 위반 없음" if not violations else "봉인 유지: 예외로 명시한 문항만")
        return 0
    print(f"\n봉인 위반 {len(bad)}문항. 최종 세트에서 빼거나(final_review.csv keep=N → build_heldout.py) "
          f"--allow로 예외를 명시하고 보고서에 사유를 적으세요.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
