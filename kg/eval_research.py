#!/usr/bin/env python3
"""재검색 회수 상한 측정 (검증 루프 (a) 단계, Sonnet 호출 없음). 11-17 v2: research_pack2 + 누락 유형 분류 + 사전 추정 용어.

문항마다 1차 묶음(pack_rw_art, 현행 규칙 조 4·형제 항 4·예산 40)을 만들고, 정답이 빠졐으면 재검색(research_pack2)을 돌려
    회수: 2차 묶음에 새로 들어온 정답 / 밀려남: 1차에는 있었는데 2차에 없는 정답
을 센다. --all이면 정답이 다 들어 있던 문항에도 재검색을 걸어 '잘못 발동했을 때의 밀려남'을 센다.
keep(1차 답변이 인용한 핵심 근거)은 1차 진입 상위 KEEP개로 근사한다.
누락 근거 유형(1차 질의 기준): A 조는 1차 묶음에 있음(항·호만 빠짐) / B 범위 안 상위 60위(조 선택에서 밀림) /
    C 범위 안 61~400위 / D 1차 라우팅 범위 밖 / E 범위 안인데 후보 400위 밖(질의 신호 부재).
--terms mini: gpt-4o-mini로 '질문 + 1차 묶음에서 부족한 법률 개념 3개'를 추정해 신호 A에 더한다(missing_terms.py).
    그 용어로 E 유형이 후보 400위 안·묶음 안에 드는지도 따로 센다.

    python kg/eval_research.py --tag research2_dev --all
    python kg/eval_research.py --tag research2_dev_terms --all --terms mini
    python kg/eval_research.py --faq data/v2/questions_heldout.jsonl --tag research2_heldout --all [--terms mini]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graph import DATA, ROOT, connect  # noqa: E402
from missing_terms import missing_terms  # noqa: E402
from research import doc_of_units, research_pack2  # noqa: E402
from retrieve import Pack, analyze, article_entries, embed_query, entry, expand, fill_text, route_items, scope_ids  # noqa: E402

KEEP = 6
TYPES = {"A": "조는 1차 묶음에 있음(항·호만 빠짐)", "B": "범위 안 상위 60위(조 선택에서 밀림)", "C": "범위 안 61~400위",
         "D": "1차 라우팅 범위 밖", "E": "범위 안인데 후보 400위 밖(질의 신호 부재)"}


def classify(gold: str, scope: set[str] | None, first_docs: set[str], doc_of: dict[str, str], rank: dict[str, int]) -> str:
    if doc_of.get(gold) in first_docs:
        return "A"
    if scope is not None and gold not in scope:
        return "D"
    r = rank.get(gold)
    if r is None:
        return "E"
    return "B" if r < 60 else "C"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faq", default=str(DATA / "v2" / "questions_faq.jsonl"))
    ap.add_argument("--tag", default="research2_dev")
    ap.add_argument("--keep", type=int, default=KEEP)
    ap.add_argument("--all", action="store_true", help="정답이 빠지지 않은 문항도 재검색 (잘못 발동 시 밀려남 측정)")
    ap.add_argument("--terms", choices=["none", "mini"], default="none", help="신호 A에 더할 부족 개념: none | mini(사전 추정)")
    ap.add_argument("--no-relax", action="store_true", help="③ 범위 완화 끄기")
    ap.add_argument("--keep-mode", choices=["top", "entries", "append"], default="top",
                    help="2차 묶음에서 1차를 얼마나 유지하나: top(진입 상위 KEEP개만, 교체) | entries(1차 진입 전부, 교체) | "
                         "append(1차 묶음 전부 유지 + 새 단위 --extra개, 밀려남 0)")
    ap.add_argument("--extra", type=int, default=20, help="append 방식에서 더하는 단위 수")
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--pool", type=int, default=400)
    args = ap.parse_args()
    if "final" in Path(args.faq).stem:
        sys.exit("최종 테스트셋은 봉인 중입니다.")
    qs = [json.loads(l) for l in Path(args.faq).open(encoding="utf-8") if l.strip()]
    d = connect()
    rows = []
    try:
        for q in qs:
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            info = analyze(d, text)
            cats = info["categories"]
            items = route_items(d, text) if "dispute_standard" in cats else None
            items = items if "dispute_standard" in cats else None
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
            # 1차 묶음 = pack_rw_art 현행 규칙. 후보 400위까지 같은 순위를 받아 유형 분류에 쓴다.
            ranked400 = entry(d, ft_query, scope, k=args.pool, pool=args.pool, vec=vec)
            rank = {u: i for i, (u, _) in enumerate(ranked400)}
            hits = article_entries(d, ranked400[:60], m=4, per_article=4, m_rule=2, item_of=item_of)
            p1_items = expand(d, hits, budget=args.budget)
            fill_text(d, p1_items)
            p1 = Pack(text, cats, [u for u, _ in hits], p1_items)
            gold = set(q["contexts"])
            s1 = set(p1.unit_ids)
            missing = gold - s1
            if not missing and not args.all:
                continue
            doc_of = doc_of_units(d, list(gold | s1), item_of)
            first_docs = {doc_of[u] for u in s1 if u in doc_of}
            types = {g: classify(g, scope, first_docs, doc_of, rank) for g in missing}
            terms = missing_terms(text, p1.items) if args.terms == "mini" else []
            keep = p1.entries if args.keep_mode == "entries" else p1.entries[:args.keep]
            p2 = research_pack2(d, text, info, cats, items, p1, keep, extra_terms=terms, budget=args.budget,
                                pool=args.pool, relax=not args.no_relax, append=args.keep_mode == "append",
                                extra_budget=args.extra)
            s2 = set(p2.unit_ids)
            # 사전 추정 용어가 E 유형을 후보 안으로 끌어오는지: 새 질의(재작성 용어 + 추정 용어)의 범위 안 400위
            e_in400 = []
            if terms:
                q2 = " ".join(dict.fromkeys([*(info.get("keywords") or []), *terms]))
                vec2 = embed_query(f"{text}\n쟁점: {info.get('issue', '')}\n용어: {q2.replace(' ', ', ')}")
                r2 = {u for u, _ in entry(d, q2, scope, k=args.pool, pool=args.pool, vec=vec2)}
                e_in400 = sorted(g for g, t in types.items() if t == "E" and g in r2)
            via = {i.unit_id: i.via for i in p2.items}
            row = {"id": q["id"], "dispute_type": q["dispute_type"], "route": "|".join(cats), "items": "|".join(items or []),
                   "n_gold": len(gold), "gold_in_1st": len(gold & s1), "missing_1st": "|".join(sorted(missing)),
                   "missing_types": "|".join(f"{g}:{types[g]}" for g in sorted(missing)),
                   "terms": "|".join(terms),
                   "recovered": "|".join(sorted(missing & s2)), "n_recovered": len(missing & s2),
                   "recovered_types": "|".join(f"{g}:{types[g]}" for g in sorted(missing & s2)),
                   "recovered_via": json.dumps({g: via.get(g, "") for g in sorted(missing & s2)}, ensure_ascii=False),
                   "e_in400_with_terms": "|".join(e_in400),
                   "evicted": "|".join(sorted((gold & s1) - s2)), "n_evicted": len((gold & s1) - s2),
                   "gold_in_2nd": len(gold & s2), "n_2nd": len(s2), "n_new_units": len(s2 - s1),
                   "tiers_2nd": json.dumps(Counter(i.via if i.via in ("1차 핵심 근거 유지", "1차 묶음 유지", "조 완성", "새 조 진입") else "확장"
                                                   for i in p2.items), ensure_ascii=False),
                   "still_missing": "|".join(sorted(gold - (s1 | s2)))}
            rows.append(row)
            print(f"  {q['id']} {q['dispute_type']:20} 1차 {row['gold_in_1st']}/{row['n_gold']} → 2차 {row['gold_in_2nd']} "
                  f"(회수 {row['n_recovered']} [{row['recovered_types']}], 밀려남 {row['n_evicted']}, 새 단위 {row['n_new_units']}) "
                  f"누락 유형 {row['missing_types']}" + (f" 용어 {row['terms']}" if terms else ""))
    finally:
        d.close()
    tgt = [r for r in rows if r["missing_1st"]]
    other = [r for r in rows if not r["missing_1st"]]
    n_missing = sum(len(r["missing_1st"].split("|")) for r in tgt)
    type_all = Counter(t.split(":")[1] for r in tgt for t in r["missing_types"].split("|") if t)
    type_rec = Counter(t.split(":")[1] for r in tgt for t in r["recovered_types"].split("|") if t)
    print(f"\n문항 {len(rows)}(재검색 대상), 1차에 정답 누락 {len(tgt)}문항 / 누락 근거 {n_missing}개  [terms={args.terms}, relax={not args.no_relax}, keep_mode={args.keep_mode}, keep={args.keep}, extra={args.extra}]")
    import statistics
    print(f"  2차 묶음 크기 중앙값 {statistics.median(r['n_2nd'] for r in rows):.0f}, 새 단위 중앙값 {statistics.median(r['n_new_units'] for r in rows):.0f}")
    print(f"  누락 유형: " + ", ".join(f"{k} {type_all[k]}" for k in "ABCDE"))
    print(f"  회수: 문항 {sum(r['n_recovered'] > 0 for r in tgt)} (근거 {sum(r['n_recovered'] for r in tgt)}개) — "
          f"유형별 " + ", ".join(f"{k} {type_rec[k]}/{type_all[k]}" for k in "ABCDE" if type_all[k]))
    print(f"  완전 회수(2차 묶음에 정답 전부): {sum(r['gold_in_2nd'] == r['n_gold'] for r in tgt)}문항 "
          f"[{', '.join(r['id'] for r in tgt if r['gold_in_2nd'] == r['n_gold'])}]")
    print(f"  부분 회수: {sum(0 < r['n_recovered'] and r['gold_in_2nd'] < r['n_gold'] for r in tgt)}문항, "
          f"회수 0: {sum(r['n_recovered'] == 0 for r in tgt)}문항 [{', '.join(r['id'] for r in tgt if r['n_recovered'] == 0)}]")
    print(f"  밀려남(누락 문항 {len(tgt)}): 문항 {sum(r['n_evicted'] > 0 for r in tgt)} / 근거 {sum(r['n_evicted'] for r in tgt)}개 "
          f"[{', '.join(r['id'] + ':' + r['evicted'] for r in tgt if r['n_evicted'])}]")
    if other:
        print(f"  잘못 발동 시 밀려남(정답 전부 있던 {len(other)}문항): 문항 {sum(r['n_evicted'] > 0 for r in other)} / "
              f"근거 {sum(r['n_evicted'] for r in other)}개 [{', '.join(r['id'] + ':' + r['evicted'] for r in other if r['n_evicted'])}]")
    if args.terms == "mini":
        e_units = [(r["id"], t.split(":")[0]) for r in tgt for t in r["missing_types"].split("|") if t.endswith(":E")]
        e400 = sum(len([x for x in r["e_in400_with_terms"].split("|") if x]) for r in tgt)
        e_pack = type_rec["E"]
        print(f"  E 유형 {len(e_units)}개: 추정 용어로 후보 400위 안 {e400}, 묶음 안 {e_pack}")
    out = ROOT / "results" / "kg" / f"{args.tag}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
