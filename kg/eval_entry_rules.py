#!/usr/bin/env python3
"""1차 검색의 조 선택 규칙 재측정 (11-17, 저자 결정 2번).

pack_rw_art의 두 상한을 바꿔 가며 예산 40 고정으로 근거 재현을 잰다.
    m_statute   법령(법률·시행령) 조 수: 4(현행) / 5 / 6   (고시·기준 조는 2 고정)
    per_article 조마다 넣는 형제 항 상한: 4(현행) / 6 / 8
9조합 + B1(범위 안 flat 40). 문항마다 진입 순위(entry k=60)는 한 번만 구해 모든 조합에 같은 것을 쓴다
(질문 임베딩이 호출마다 미세하게 달라 조합 간 비교에 잡음이 끼지 않게). B1은 같은 순위의 상위 40.

지표: 근거 재현 / 전부 포함 / 2개+ 전부 / 근거 1개 문항 / 품목 문항(정답에 std-가 있는 문항) / 묶음 크기 중앙값. 엄격·동등 집합 둘 다.
채택 기준(저자): 개발 42에서 근거 재현 +3 이상이고 2개+ 전부가 줄지 않을 것 → 보류 28로 확인(33/50보다 나쁘지 않으면 채택).

    python kg/eval_entry_rules.py --tag entry_rules_dev
    python kg/eval_entry_rules.py --faq data/v2/questions_heldout.jsonl --tag entry_rules_heldout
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
from retrieve import (Item, analyze, article_entries, embed_query, entry, expand, route_items,  # noqa: E402
                      scope_ids)

sys.path.insert(0, str(ROOT / "analyze"))
from gold_equiv import load_equiv  # noqa: E402

COMBOS = [(m, pa) for pa in (4, 6, 8) for m in (4, 5, 6)]  # (m_statute, per_article)
M_RULE = 2


def cond_name(m: int, pa: int) -> str:
    return f"art{m}_sib{pa}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faq", default=str(DATA / "v2" / "questions_faq.jsonl"))
    ap.add_argument("--tag", default="entry_rules_dev")
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--pool", type=int, default=400)
    args = ap.parse_args()
    if "final" in Path(args.faq).stem:
        sys.exit("최종 테스트셋은 봉인 중입니다.")
    qs = [json.loads(l) for l in Path(args.faq).open(encoding="utf-8") if l.strip()]
    equiv = load_equiv()
    conds = [cond_name(m, pa) for m, pa in COMBOS] + ["b1_flat40"]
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
            ranked = entry(d, ft_query, scope, k=60, pool=args.pool, vec=vec)
            got: dict[str, list[str]] = {}
            for m, pa in COMBOS:
                hits = article_entries(d, ranked, m=m, per_article=pa, m_rule=M_RULE, item_of=item_of)
                got[cond_name(m, pa)] = [i.unit_id for i in expand(d, hits, budget=args.budget)]
            got["b1_flat40"] = [u for u, _ in ranked[:args.budget]]
            gold = set(q["contexts"])
            row = {"id": q["id"], "dispute_type": q["dispute_type"], "n_gold": len(gold), "route": "|".join(cats),
                   "items": "|".join(items or []), "gold": "|".join(sorted(gold))}
            for c in conds:
                row[f"{c}_hit"] = len(gold & set(got[c]))
                row[f"{c}_hit_eq"] = sum(g in got[c] or bool((equiv.get(g, set()) | set(q.get("equiv", {}).get(g, [])))
                                                             & set(got[c])) for g in gold)
                row[f"{c}_n"] = len(got[c])
                row[f"{c}_missing"] = "|".join(sorted(gold - set(got[c])))
            rows.append(row)
            print(f"  {q['id']} {q['dispute_type']:20} " + " ".join(f"{c.split('_')[0][3:]}/{c.split('_')[1][3:]}:{row[c + '_hit']}"
                                                                for c in conds[:-1]) + f" b1:{row['b1_flat40_hit']}/{len(gold)}")
    finally:
        d.close()
    n_gold = sum(r["n_gold"] for r in rows)
    multi = [r for r in rows if r["n_gold"] >= 2]
    single = [r for r in rows if r["n_gold"] == 1]
    std_q = [r for r in rows if "std-" in r["gold"]]
    print(f"\n문항 {len(rows)} (근거 2개+ {len(multi)}, 1개 {len(single)}, 품목 {len(std_q)}), 정답 근거 {n_gold}, 예산 {args.budget}")
    summary = {}
    for suffix, label in (("_hit", "엄격"), ("_hit_eq", "동등 집합 인정")):
        print(f"\n[{label}]  {'조건':12} {'근거 재현':>10} {'전부 포함':>8} {'2개+ 전부':>9} {'근거1 문항':>9} {'품목 근거':>9} {'크기 중앙값':>8}")
        for c in conds:
            hit = sum(r[f"{c}{suffix}"] for r in rows)
            full = sum(r[f"{c}{suffix}"] == r["n_gold"] for r in rows)
            mfull = sum(r[f"{c}{suffix}"] == r["n_gold"] for r in multi)
            sfull = sum(r[f"{c}{suffix}"] == 1 for r in single)
            shit, sn = sum(r[f"{c}{suffix}"] for r in std_q), sum(r["n_gold"] for r in std_q)
            size = statistics.median(r[f"{c}_n"] for r in rows)
            print(f"  {c:12} {hit:>4}/{n_gold} ({hit / n_gold:4.0%}) {full:>4}/{len(rows)} {mfull:>5}/{len(multi)} "
                  f"{sfull:>5}/{len(single)} {shit:>5}/{sn} {size:>8.0f}")
            summary[f"{c}{suffix}"] = {"hit": hit, "full": full, "multi_full": mfull, "single": sfull, "std": shit, "size": size}
    out = ROOT / "results" / "kg" / f"retrieval_{args.tag}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"faq": args.faq, "budget": args.budget, "pool": args.pool, "m_rule": M_RULE, "combos": COMBOS,
            "n": len(rows), "n_gold": n_gold, "n_multi": len(multi), "n_single": len(single), "n_std": len(std_q), "summary": summary}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
