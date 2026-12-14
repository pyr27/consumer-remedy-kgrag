#!/usr/bin/env python3
"""검색만 평가 (답변 생성 없음): FAQ 42문항의 정답 근거가 LLM에 넘길 묶음에 들어오는가.

조건
    flat_vec4      범위 없이 vector 상위 4개 (≈ 베이스라인 cite: 항 단위 top-4)
    flat_hyb8      범위 없이 hybrid 상위 8개
    route_entry    라우팅 범위 안 hybrid 상위 8개 (확장 없음)
    route_pack     route_entry + 관계 확장 (근거 묶음, 예산 40)
    pack_rw        + 질의 재작성 (LLM이 뽑은 법률 용어로 fulltext, 질문+쟁점+용어로 vector)
    pack_art       + 조 단위 진입 (단위 순위를 조로 묶어 상위 조의 항들을 진입으로)
    pack_rw_art    재작성 + 조 단위 진입
    flat_sized     범위 없이 hybrid 상위 N개, N = 그 문항 pack_rw_art의 크기
                   (묶음이 '조항을 많이 넣어서' 이긴 것인지 가르는 대조군)
    b1_flat40      [그래프 없는 베이스라인 1, 11-12] 라우팅·재작성 유지, 범위 안 hybrid 상위 40 단위 (조 단위 진입·확장 없음)
    b2_chunk40     [그래프 없는 베이스라인 2, 11-12] B1 + 조 머리 문장·항·호를 합친 조 단위 청크로 재색인(build_chunks.py),
                   상위 청크의 단위를 40개까지 (라우팅·조 단위 묶음은 그래프 없이도 되므로, 그래프 고유 기여를 가르는 대조군)
라우팅
    --route llm     LLM이 Category를 고름 (실제 시스템)
    --route oracle  FAQ dispute_type으로 정답 Category를 줌 (라우팅 오류를 뺀 상한)
품목 (dispute_standard로 라우팅된 문항에만 적용)
    --items none    품목 없이 분쟁해결기준 전체 (10-22까지의 방식)
    --items llm     LLM 2단계 품목 라우팅 (retrieve.route_items)
    --items oracle  정답 std 근거의 품종이 속한 품목 (data/item_categories.csv std_docs) — 품목 라우팅 오류를 뺀 상한
정답 동등 집합: *_hit_eq는 정답 std 단위 대신 저자가 승인한 같은 기준의 별표 Ⅱ 단위가 묶음에 있어도 맞힌 것으로 센다
    (data/v2/gold_equiv_review.csv). *_hit(엄격)과 함께 보고한다.

사용
    python kg/eval_retrieval.py --route llm --tag r1
    python kg/eval_retrieval.py --route oracle --tag r1
    python kg/eval_retrieval.py --route llm --items llm --pool 2000 --tag pool2000   # 후필터 후보 풀 가설(11-08)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graph import DATA, ROOT, connect  # noqa: E402
import retrieve as rt  # noqa: E402
from retrieve import analyze, embed_query, entry, retrieve, retrieve_chunks, route_items  # noqa: E402

sys.path.insert(0, str(ROOT / "analyze"))
from gold_equiv import load_equiv  # noqa: E402

ORACLE = {"continuous_contract": ["continuous"], "ecommerce_refund": ["ecommerce"],
          "door_sales": ["door_sales"], "term": [], "product_quality": ["dispute_standard"]}
# pack_*: 라우팅 범위 + 확장. rw = 법률 용어 재작성, art = 조 단위 진입
CONDS = ["flat_vec4", "flat_hyb8", "route_entry", "route_pack", "pack_rw", "pack_art", "pack_rw_art", "flat_sized",
         "b1_flat40", "b2_chunk40"]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=5).stdout.strip() or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faq", default=str(DATA / "v2" / "questions_faq.jsonl"))
    ap.add_argument("--route", choices=["llm", "oracle"], default="llm")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--items", choices=["none", "llm", "oracle"], default="none")
    ap.add_argument("--pool", type=int, default=400,
                    help="범위로 걸러내기 전 색인 후보 수 (기본 400). 후필터 가설(11-08): 개발 42로 400 vs 2000 비교")
    ap.add_argument("--unseal", action="store_true",
                    help="최종 테스트셋(questions_final)은 6주차 최종 평가 전까지 봉인. 이 플래그 없이는 실행하지 않는다 (11-12)")
    args = ap.parse_args()
    pool = args.pool
    if "final" in Path(args.faq).stem and not args.unseal:
        sys.exit("최종 테스트셋은 봉인 중입니다. 최종 평가에서만 --unseal과 함께 실행하세요 (analyze/check_seal.py 참고).")

    qs = [json.loads(l) for l in Path(args.faq).open(encoding="utf-8") if l.strip()]
    equiv = load_equiv()
    std_item: dict[str, list[str]] = {}
    for r in csv.DictReader((DATA / "item_categories.csv").open(encoding="utf-8-sig")):
        for doc in filter(None, r["std_docs"].split("|")):
            std_item.setdefault(doc, []).append(r["item_id"])
    d = connect()
    rows = []
    try:
        graph_stats = {k: d.execute_query(c)[0][0]["n"] for k, c in (
            ("units", "MATCH (u:Unit) RETURN count(u) AS n"), ("sub_of", "MATCH ()-[r:SUB_OF]->() RETURN count(r) AS n"),
            ("semantic", "MATCH ()-[r:REFERS_TO|DELEGATES_TO|OVERRIDES|USES_TERM]->() RETURN count(r) AS n"))}
        for q in qs:
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            vec = embed_query(text)
            info = analyze(d, text)
            cats = ORACLE[q["dispute_type"]] if args.route == "oracle" else info["categories"]
            items = None
            if "dispute_standard" in cats and args.items == "llm":
                items = route_items(d, text)
            elif "dispute_standard" in cats and args.items == "oracle":
                items = sorted({i for u in q["contexts"] if u.startswith("std-") for i in std_item.get(u.rsplit("-", 1)[0], [])})
            got = {
                "flat_vec4": [u for u, _ in entry(d, text, None, k=4, pool=pool, vec=vec, mode="vector")],
                "flat_hyb8": [u for u, _ in entry(d, text, None, k=args.k, pool=pool, vec=vec)],
            }
            base = retrieve(d, text, cats, k=args.k, budget=args.budget, vec=vec, items=items, pool=pool)
            got["route_entry"] = base.entries
            got["route_pack"] = base.unit_ids
            got["pack_rw"] = retrieve(d, text, cats, k=args.k, budget=args.budget, rewrite=info, items=items,
                                      pool=pool).unit_ids
            got["pack_art"] = retrieve(d, text, cats, k=args.k, budget=args.budget, vec=vec,
                                       by_article=True, items=items, pool=pool).unit_ids
            pack = retrieve(d, text, cats, k=args.k, budget=args.budget, rewrite=info, by_article=True, items=items,
                            pool=pool)
            got["pack_rw_art"] = pack.unit_ids
            got["flat_sized"] = [u for u, _ in entry(d, text, None, k=len(pack.unit_ids), pool=pool, vec=vec)]
            got["b1_flat40"] = retrieve(d, text, cats, k=args.budget, budget=args.budget, rewrite=info, items=items,
                                        pool=pool, expand_on=False).unit_ids
            got["b2_chunk40"] = retrieve_chunks(d, text, cats, rewrite=info, items=items, budget=args.budget, pool=pool)
            gold = set(q["contexts"])
            row = {"id": q["id"], "dispute_type": q["dispute_type"], "n_gold": len(gold),
                   "multi": len(gold) >= 2, "route": "|".join(cats), "items": "|".join(items or []),
                   "route_ok": all(c in cats for c in ORACLE[q["dispute_type"]])}
            for c in CONDS:
                row[f"{c}_hit"] = len(gold & set(got[c]))
                # 문항별 동등 근거(q["equiv"], 저자 지정)는 그 문항에서만 인정한다
                row[f"{c}_hit_eq"] = sum(g in got[c] or bool((equiv.get(g, set()) | set(q.get("equiv", {}).get(g, [])))
                                                             & set(got[c])) for g in gold)
                row[f"{c}_n"] = len(got[c])
            row["pack_roles"] = json.dumps({i.unit_id: i.role for i in pack.items if i.unit_id in gold},
                                           ensure_ascii=False)
            row["missing"] = "|".join(sorted(gold - set(got["pack_rw_art"])))
            row["gold"] = "|".join(sorted(gold))
            rows.append(row)
            print(f"  {q['id']} {q['dispute_type']:20} route={cats} pack_rw_art {row['pack_rw_art_hit']}/{len(gold)} "
                  f"({row['pack_rw_art_n']}개)")
    finally:
        d.close()

    n_gold = sum(r["n_gold"] for r in rows)
    multi = [r for r in rows if r["multi"]]
    print(f"\n라우팅={args.route}, 문항 {len(rows)} (근거 2개+ {len(multi)}), 정답 근거 {n_gold}")
    if args.route == "llm":
        print(f"라우팅 정확(oracle Category 포함): {sum(r['route_ok'] for r in rows)}/{len(rows)}")
    print(f"품목={args.items}, 정답 동등 집합 {sum(len(v) for v in equiv.values())}쌍 (std 단위 {len(equiv)}개)")
    std_q = [r for r in rows if "std-" in r["gold"]]
    for suffix, label in (("_hit", "엄격"), ("_hit_eq", "동등 집합 인정")):
        print(f"\n[{label}]  {'조건':12} {'근거 재현':>12} {'전부 포함':>8} {'2개+ 전부':>9} {'품목 문항 근거':>12} {'묶음 크기 중앙값':>14}")
        for c in CONDS:
            hit = sum(r[f"{c}{suffix}"] for r in rows)
            full = sum(r[f"{c}{suffix}"] == r["n_gold"] for r in rows)
            mfull = sum(r[f"{c}{suffix}"] == r["n_gold"] for r in multi)
            shit, sn = sum(r[f"{c}{suffix}"] for r in std_q), sum(r["n_gold"] for r in std_q)
            size = statistics.median(r[f"{c}_n"] for r in rows)
            print(f"  {c:12} {hit:>4}/{n_gold} ({hit / n_gold:4.0%}) {full:>4}/{len(rows)} {mfull:>5}/{len(multi)} "
                  f"{shit:>6}/{sn:<5} {size:>10.0f}")
    print("\npack_rw_art에서 빠진 근거:")
    for r in rows:
        if r["missing"]:
            print(f"  {r['id']} ({r['dispute_type']}, route={r['route']}, items={r['items']}): {r['missing']}")

    out = ROOT / "results" / "kg" / f"retrieval_{args.route}_{args.tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # 실행 설정을 결과 옆에 남긴다 (전에는 파일명·PROGRESS.md에만 있었다 — 코드 리뷰 M8, 11-12)
    meta = {"written": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(), "faq": str(args.faq),
            "n_questions": len(rows), "route": args.route, "items": args.items, "k": args.k, "budget": args.budget,
            "pool": pool, "router_version": rt.ROUTER_VERSION, "route_model": rt.CHAT_MODEL,
            "embed_model": rt.EMBED_MODEL, "item_version": rt.ITEM_VERSION, "graph": graph_stats,
            "totals": {c: {"hit": sum(r[f"{c}_hit"] for r in rows), "hit_eq": sum(r[f"{c}_hit_eq"] for r in rows)}
                       for c in CONDS}, "n_gold": n_gold}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out} (+ .meta.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
