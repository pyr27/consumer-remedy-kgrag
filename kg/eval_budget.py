#!/usr/bin/env python3
"""예산 대조 (11-17, 저자 지시: (c) 착수 전). 재검색 append 2차(1차 40 + 새 단위 ≤20 ≈ 61)가
"처음부터 예산 61로 넣은 1차 묶음"보다 누락 문항을 더 회수하는지 검색만으로 잰다.

조건(문항마다 같은 진입 순위를 씀):
    pack40    pack_rw_art 현행(조 4·형제 항 4, 예산 40) — 재검색의 1차 묶음
    pack61    같은 규칙, 예산 61
    b1_40     범위 안 flat 상위 40 (B1)
    b1_61     범위 안 flat 상위 61
    fill61    pack40 + 범위 안 flat 차순위(묶음에 없는 단위)로 61까지 채움 — "같은 61단위를 처음부터, 재검색 없이"에 가장 가까운 대조(Claude Code 추가)
    append    pack40 + research_pack2(append, 새 단위 ≤20) — 누락 문항·정답 전부 있던 문항 모두에 발동(상한 측정)
지표: 근거 재현 / 전부 포함 / 2개+ 전부 / 묶음 크기 중앙값, 그리고 **pack40에서 정답이 빠진 문항** 중 각 조건에서 완전 회수·부분 회수한 수.
저자 결정 규칙: pack61 완전 회수 ≥ append 완전 회수면 멈추고 보고(루프 대신 예산 확대), append가 더 많으면 (c) 진행.

    python kg/eval_budget.py --tag budget_dev
    python kg/eval_budget.py --faq data/v2/questions_heldout.jsonl --tag budget_heldout
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graph import DATA, ROOT, connect  # noqa: E402
from research import research_pack2  # noqa: E402
from retrieve import Pack, analyze, article_entries, embed_query, entry, expand, fill_text, route_items, scope_ids  # noqa: E402

sys.path.insert(0, str(ROOT / "analyze"))
from gold_equiv import load_equiv  # noqa: E402

CONDS = ["pack40", "pack61", "b1_40", "b1_61", "fill61", "append"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faq", default=str(DATA / "v2" / "questions_faq.jsonl"))
    ap.add_argument("--tag", default="budget_dev")
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--big", type=int, default=61, help="확대 예산")
    ap.add_argument("--extra", type=int, default=20, help="append 방식에서 더하는 단위 수")
    ap.add_argument("--pool", type=int, default=400)
    args = ap.parse_args()
    if "final" in Path(args.faq).stem:
        sys.exit("최종 테스트셋은 봉인 중입니다.")
    qs = [json.loads(l) for l in Path(args.faq).open(encoding="utf-8") if l.strip()]
    equiv = load_equiv()
    d = connect()
    rows = []
    try:
        for q in qs:
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            info = analyze(d, text)
            cats = info["categories"]
            items = route_items(d, text) if "dispute_standard" in cats else None
            ft_query = " ".join(info["keywords"]) if info.get("keywords") else text
            vec = embed_query(f"{text}\n쟁점: {info.get('issue', '')}\n용어: {', '.join(info.get('keywords') or [])}") \
                if info.get("keywords") else embed_query(text)
            scope = scope_ids(d, cats, items)
            item_of = None
            if items:
                recs, _, _ = d.execute_query(
                    "MATCH (c:Category)-[:APPLIES_TO]->(u:Unit) WHERE c.category_id IN $items "
                    "RETURN u.unit_id AS id, c.category_id AS item", {"items": items})
                item_of = {r["id"]: r["item"] for r in recs}
            ranked = entry(d, ft_query, scope, k=args.pool, pool=args.pool, vec=vec)
            hits = article_entries(d, ranked[:60], m=4, per_article=4, m_rule=2, item_of=item_of)
            p1_items = expand(d, hits, budget=args.budget)
            fill_text(d, p1_items)
            p1 = Pack(text, cats, [u for u, _ in hits], p1_items)
            got = {"pack40": p1.unit_ids,
                   "pack61": [i.unit_id for i in expand(d, hits, budget=args.big)],
                   "b1_40": [u for u, _ in ranked[:args.budget]],
                   "b1_61": [u for u, _ in ranked[:args.big]]}
            s40 = set(p1.unit_ids)
            got["fill61"] = p1.unit_ids + [u for u, _ in ranked if u not in s40][:max(0, args.big - len(s40))]
            p2 = research_pack2(d, text, info, cats, items, p1, p1.entries, budget=args.budget, pool=args.pool,
                                relax=True, append=True, extra_budget=args.extra)
            got["append"] = p2.unit_ids
            gold = set(q["contexts"])
            missing40 = gold - set(got["pack40"])
            row = {"id": q["id"], "dispute_type": q["dispute_type"], "n_gold": len(gold), "route": "|".join(cats),
                   "items": "|".join(items or []), "gold": "|".join(sorted(gold)), "missing_pack40": "|".join(sorted(missing40))}
            for c in CONDS:
                s = set(got[c])
                row[f"{c}_hit"] = len(gold & s)
                row[f"{c}_hit_eq"] = sum(g in s or bool((equiv.get(g, set()) | set(q.get("equiv", {}).get(g, []))) & s) for g in gold)
                row[f"{c}_n"] = len(s)
                row[f"{c}_missing"] = "|".join(sorted(gold - s))
                row[f"{c}_recovered"] = "|".join(sorted(missing40 & s))
            rows.append(row)
            print(f"  {q['id']} {q['dispute_type']:20} " + " ".join(f"{c}:{row[c + '_hit']}" for c in CONDS)
                  + f" /{len(gold)}" + (f"  누락40 {row['missing_pack40']}" if missing40 else ""))
    finally:
        d.close()
    n_gold = sum(r["n_gold"] for r in rows)
    multi = [r for r in rows if r["n_gold"] >= 2]
    tgt = [r for r in rows if r["missing_pack40"]]
    n_missing = sum(len(r["missing_pack40"].split("|")) for r in tgt)
    print(f"\n문항 {len(rows)} (근거 2개+ {len(multi)}), 정답 근거 {n_gold}; pack40 누락 {len(tgt)}문항·{n_missing}근거")
    summary = {}
    for suffix, label in (("_hit", "엄격"), ("_hit_eq", "동등 집합 인정")):
        print(f"\n[{label}]  {'조건':8} {'근거 재현':>10} {'전부 포함':>8} {'2개+ 전부':>9} {'크기 중앙값':>8} | 누락 문항 {len(tgt)}: {'회수 근거':>6} {'완전':>4} {'부분':>4}")
        for c in CONDS:
            hit = sum(r[f"{c}{suffix}"] for r in rows)
            full = sum(r[f"{c}{suffix}"] == r["n_gold"] for r in rows)
            mfull = sum(r[f"{c}{suffix}"] == r["n_gold"] for r in multi)
            size = statistics.median(r[f"{c}_n"] for r in rows)
            rec = sum(len(r[f"{c}_recovered"].split("|")) if r[f"{c}_recovered"] else 0 for r in tgt)
            comp = sum(r[f"{c}{suffix}"] == r["n_gold"] for r in tgt)
            part = sum(bool(r[f"{c}_recovered"]) and r[f"{c}{suffix}"] != r["n_gold"] for r in tgt)
            print(f"  {c:8} {hit:>4}/{n_gold} ({hit / n_gold:4.0%}) {full:>4}/{len(rows)} {mfull:>5}/{len(multi)} {size:>8.0f} | "
                  f"{rec:>6}/{n_missing} {comp:>4} {part:>4}")
            summary[f"{c}{suffix}"] = {"hit": hit, "full": full, "multi_full": mfull, "size": size,
                                      "recovered_units": rec, "complete": comp, "partial": part}
    print("\n누락 문항별 완전 회수(엄격):")
    for r in tgt:
        marks = " ".join(f"{c}:{'O' if r[c + '_hit'] == r['n_gold'] else ('△' if r[c + '_recovered'] else '-')}" for c in CONDS[1:])
        print(f"  {r['id']} {marks}  누락 {r['missing_pack40']}")
    out = ROOT / "results" / "kg" / f"retrieval_{args.tag}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"faq": args.faq, "budget": args.budget, "big": args.big, "extra": args.extra, "pool": args.pool, "conds": CONDS,
            "n": len(rows), "n_gold": n_gold, "n_multi": len(multi), "n_missing_q": len(tgt), "n_missing_units": n_missing, "summary": summary}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
