#!/usr/bin/env python3
"""실험 1 (11-23, 저자 지시, 1회·기준 고정): '다음 각 호' 머리 문장의 직계 호 누락 + fill61h 규칙.

정의(고정)
  머리 문장 = 묶음 안 단위 중 본문에 "다음 각 호"가 있고 SUB_OF로 딸린 직계 단위(호)가 1개 이상인 것.
  누락 = 그 직계 호 중 묶음에 없는 것.
조건(문항마다 같은 진입 순위)
  fill61       pack40 + 범위 안 flat 차순위로 61까지 (현행 1차 묶음)
  fill61h      pack40 + **pack40 안 머리 문장의 직계 호(묶음 순서, 호 번호 순)** + 범위 안 flat 차순위, 전체 61 상한
  b1_61        범위 안 flat 상위 61 (B1)
  noroute61    범위 없는 flat 상위 61 (라우팅만 끈 B1: 질의 재작성·하이브리드·예산 동일) — 최종 평가 조건 추가(11-23)
채택 기준(사전 고정): 개발·보류 모두 fill61h 근거 재현 ≥ fill61, 밀려난 정답(fill61에 있고 fill61h에 없음) ≤ 1개.

    python kg/eval_heads.py --tag heads_dev
    python kg/eval_heads.py --faq data/v2/questions_heldout.jsonl --tag heads_heldout
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graph import DATA, ROOT, connect  # noqa: E402
from retrieve import Pack, analyze, article_entries, embed_query, entry, expand, fill_text, route_items, scope_ids  # noqa: E402

sys.path.insert(0, str(ROOT / "analyze"))
from split_report import split_ids  # noqa: E402

CONDS = ["fill61", "fill61h", "b1_61", "noroute61"]
HEAD_RE = re.compile(r"다음\s*각\s*호")
CHILD_Q = """UNWIND $ids AS id
MATCH (h:Unit {unit_id: id})
WHERE h.text =~ '(?s).*다음\\\\s*각\\\\s*호.*'
MATCH (c:Unit)-[:SUB_OF]->(h)
RETURN id, collect(c.unit_id) AS kids"""


def num_key(uid: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"[-_]", uid)]


def heads_with_kids(d, ids: list[str]) -> dict[str, list[str]]:
    recs, _, _ = d.execute_query(CHILD_Q, {"ids": ids})
    return {r["id"]: sorted(r["kids"], key=num_key) for r in recs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faq", default=str(DATA / "v2" / "questions_faq.jsonl"))
    ap.add_argument("--tag", default="heads_dev")
    ap.add_argument("--pool", type=int, default=400)
    args = ap.parse_args()
    if "final" in Path(args.faq).stem:
        sys.exit("최종 테스트셋은 봉인 중입니다.")
    qs = [json.loads(l) for l in Path(args.faq).open(encoding="utf-8") if l.strip()]
    d = connect()
    rows, gaps = [], []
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
            p1_items = expand(d, hits, budget=40)
            fill_text(d, p1_items)
            p40 = Pack(text, cats, [u for u, _ in hits], p1_items).unit_ids
            s40 = set(p40)
            fill61 = p40 + [u for u, _ in ranked if u not in s40][:max(0, 61 - len(s40))]
            # fill61h: pack40 안 머리 문장의 직계 호 먼저
            hk40 = heads_with_kids(d, p40)
            h = list(p40)
            for hid in p40:
                for kid in hk40.get(hid, []):
                    if len(h) >= 61:
                        break
                    if kid not in h:
                        h.append(kid)
            sh = set(h)
            fill61h = h + [u for u, _ in ranked if u not in sh][:max(0, 61 - len(h))]
            noroute = [u for u, _ in entry(d, ft_query, None, k=61, pool=args.pool, vec=vec)]
            got = {"fill61": fill61, "fill61h": fill61h, "b1_61": [u for u, _ in ranked[:61]], "noroute61": noroute}
            gold = set(q["contexts"])
            # 머리 문장 직계 호 누락(fill61 기준)
            hk = heads_with_kids(d, fill61)
            sf = set(fill61)
            for hid, kids in hk.items():
                miss = [k for k in kids if k not in sf]
                if miss:
                    gaps.append({"id": q["id"], "head": hid, "head_in_pack40": hid in s40, "n_kids": len(kids),
                                 "missing": "|".join(miss), "missing_gold": "|".join(m for m in miss if m in gold)})
            row = {"id": q["id"], "n_gold": len(gold), "gold": "|".join(sorted(gold))}
            for c in CONDS:
                s = set(got[c])
                row[f"{c}_hit"] = len(gold & s)
                row[f"{c}_n"] = len(got[c])
                row[f"{c}_missing"] = "|".join(sorted(gold - s))
            row["pushed_out"] = "|".join(sorted((gold & set(fill61)) - set(fill61h)))
            row["gained_h"] = "|".join(sorted((gold & set(fill61h)) - set(fill61)))
            row["n_head_kids_added"] = len([u for u in h if u not in s40])
            rows.append(row)
            print(f"  {q['id']} " + " ".join(f"{c}:{row[c + '_hit']}" for c in CONDS) + f" /{len(gold)}"
                  + (f"  +h {row['gained_h']}" if row["gained_h"] else "") + (f"  밀림 {row['pushed_out']}" if row["pushed_out"] else ""))
    finally:
        d.close()

    n_by = {r["id"]: r["n_gold"] for r in rows}
    by = {r["id"]: r for r in rows}
    groups = [("전체", sorted(n_by))] + split_ids(n_by)
    print(f"\n[머리 문장 직계 호 누락, fill61 기준] 문항 {len({g['id'] for g in gaps})}/{len(rows)}, 머리 문장 {len(gaps)}개 "
          f"(그중 pack40 안 {sum(g['head_in_pack40'] for g in gaps)}), 빠진 호 {sum(len(g['missing'].split('|')) for g in gaps)}단위, "
          f"그중 정답 근거 {sum(len(g['missing_gold'].split('|')) for g in gaps if g['missing_gold'])}"
          f" ({', '.join(m for g in gaps if g['missing_gold'] for m in g['missing_gold'].split('|'))})")
    print("\n| 조건 | " + " | ".join(f"{g} ({len(ids)}) 재현 · 전부 포함" for g, ids in groups) + " |")
    print("|---|" + "---|" * len(groups))
    for c in CONDS:
        cells = []
        for g, ids in groups:
            hit = sum(by[i][f"{c}_hit"] for i in ids)
            n = sum(n_by[i] for i in ids)
            full = sum(by[i][f"{c}_hit"] == n_by[i] for i in ids)
            cells.append(f"{hit}/{n} · {full}/{len(ids)}")
        print(f"| {c} | " + " | ".join(cells) + " |")
    pushed = [u for r in rows if r["pushed_out"] for u in r["pushed_out"].split("|")]
    gained = [u for r in rows if r["gained_h"] for u in r["gained_h"].split("|")]
    hit_f, hit_h = sum(r["fill61_hit"] for r in rows), sum(r["fill61h_hit"] for r in rows)
    print(f"\nfill61h vs fill61: 근거 재현 {hit_f} → {hit_h}, 새로 든 정답 {len(gained)} ({', '.join(gained) or '-'}), "
          f"밀려난 정답 {len(pushed)} ({', '.join(pushed) or '-'}), 문항당 추가된 직계 호 평균 "
          f"{sum(r['n_head_kids_added'] for r in rows) / len(rows):.1f}")
    print(f"채택 기준(이 세트): 재현 줄지 않음 {'O' if hit_h >= hit_f else 'X'}, 밀려난 정답 ≤1 {'O' if len(pushed) <= 1 else 'X'}")
    out = ROOT / "results" / "kg" / f"retrieval_{args.tag}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with out.with_name(f"heads_gaps_{args.tag}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "head", "head_in_pack40", "n_kids", "missing", "missing_gold"])
        w.writeheader()
        w.writerows(gaps)
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
