#!/usr/bin/env python3
"""검색 보강 v2 단계별 측정 (docs/retrieval_v2.md 5절). 검색만 — 생성·채점 호출 없음. 개발 42 전용(최종 48은 봉인).

    python kg/eval_v2.py --graph v1 --tag s0     # S0: v1 그래프(bolt 7687) 기준선 재현
    python kg/eval_v2.py --graph v2 --tag s1     # S1: 별표 복원 그래프(bolt 7688), 라우팅·예산은 v1 그대로
    python kg/eval_v2.py --compare s0 s1         # 밀려난 명시 근거·새로 든 근거

묶음: fill61(pack40 + 범위 안 flat 차순위로 61까지 — 최종 설정 v1)과 B1 flat 61. 만드는 법은 kg/eval_budget.py와 같다.
지표: 명시 근거(현재 정답 contexts) 재현·전부 포함, 필요 근거(data/v2/needed_gold_dev.csv, 저자 승인분) 재현·전부 포함, 근거 1개 / 2개+ 분리.
별표 조각(stdg-b2-*) ID는 v2 그래프에 없다. 개발 42의 명시·필요 근거에는 stdg-b2가 없어(11-30 기준) 엄격 대조가 그대로 가능하다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RK = ROOT / "results" / "kg"
PORT = {"v1": "7687", "v2": "7688"}
CONDS = ["fill61", "b1_61"]


SET = "dev"  # --set heldout(12-04 저자 지시: 보류 28 확인 1회)이면 보류 문항. 보류에는 필요 근거 표가 없어 명시 근거만 센다


def load_gold() -> tuple[list[dict], dict[str, set], dict[str, set]]:
    qs = [json.loads(l) for l in (ROOT / "data" / "v2" / {"heldout": "questions_heldout.jsonl", "final": "questions_final.jsonl", "cases": "questions_cases.jsonl"}.get(SET, "questions_faq.jsonl")).open(encoding="utf-8") if l.strip()]
    explicit = {q["id"]: {t.split("|")[0] for t in q["contexts"]} for q in qs}  # 명시 근거 'a|b'(12-04)도 필요 근거와 같은 식: 첫 ID로 대표
    OR_ALIAS.update({alt: t.split("|")[0] for q in qs for t in q["contexts"] for alt in t.split("|")[1:]})
    if SET in ("heldout", "final", "cases"):
        return qs, explicit, explicit
    needed = {}
    with (ROOT / "data" / "v2" / "needed_gold_dev.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            toks = r["필요 근거"].split()
            needed[r["qid"]] = {t.split("|")[0] for t in toks}  # 'a|b'(둘 중 하나면 충족, 12-03)는 첫 ID로 대표
            OR_ALIAS.update({alt: t.split("|")[0] for t in toks for alt in t.split("|")[1:]})
    return qs, explicit, needed


OR_ALIAS: dict[str, str] = {}  # 대안 ID → 대표 ID. 묶음을 셀 때 대안이 들어 있으면 대표가 든 것으로 본다


def canon(packs: dict) -> dict:
    """묶음 안의 대안 ID를 대표 ID로 바꾼 사본(필요 근거의 'a|b' 처리). 별표 복원 행(stdr-)은 v2 말뭉치 ID라 v1 그래프 묶음에서는 들 수 없다."""
    return {i: {k: ([OR_ALIAS.get(u, u) for u in v] if isinstance(v, list) and k in ("pack40", "fill61", "b1_61", "item_slot") else v) for k, v in p.items()} for i, p in packs.items()}


ITEM_SLOTS = 8  # 업종 기준 자리(retrieval_v2.md 2절, 고정)


def build(graph: str, tag: str, parallel: bool = False) -> dict:
    os.environ["NEO4J_URI"] = f"bolt://localhost:{PORT[graph]}"
    sys.path.insert(0, str(ROOT / "kg"))
    from build_graph import connect
    from retrieve import Pack, analyze, article_entries, embed_query, entry, expand, fill_text, route_items, scope_ids
    qs, _, _ = load_gold()
    d = connect()
    packs = {}
    try:
        n_units = d.execute_query("MATCH (u:Unit) RETURN count(u) AS n")[0][0]["n"]
        n_stdr = d.execute_query("MATCH (u:Unit) WHERE u.unit_id STARTS WITH 'stdr-' RETURN count(u) AS n")[0][0]["n"]
        print(f"[{graph}] 단위 {n_units} (복원 단위 {n_stdr})")
        for q in qs:
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            info = analyze(d, text)
            cats = info["categories"]
            routed_std = "dispute_standard" in cats
            # (2) 병행 검색: 품목 판별을 항상 한 번 부른다. dispute_standard로 라우팅된 문항은 v1 경로 그대로(자리 수 변화 없음)
            items_all = route_items(d, text) if (routed_std or parallel) else []
            items = items_all if routed_std else None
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
            ranked = entry(d, ft_query, scope, k=400, pool=400, vec=vec)
            hits = article_entries(d, ranked[:60], m=4, per_article=4, m_rule=2, item_of=item_of)
            p1_items = expand(d, hits, budget=40)
            fill_text(d, p1_items)
            p1 = Pack(text, cats, [u for u, _ in hits], p1_items)
            s40 = set(p1.unit_ids)
            slot: list[str] = []
            if parallel and not routed_std and items_all:
                # 업종 기준 자리: 고른 품목의 기준 행(복원 stdr + 그 품목 std 행)을 질의와의 hybrid 순위로 최대 8개(품목 2개면 4 + 4).
                # 품목 단위 안에서의 순위가 필요하므로 후보 풀은 말뭉치 전체(pool = 단위 수)로 받는다 — 본 검색의 pool 400은 그대로.
                per = ITEM_SLOTS // len(items_all)
                for it in items_all:
                    recs, _, _ = d.execute_query("MATCH (c:Category {category_id: $i})-[:APPLIES_TO]->(u:Unit) RETURN u.unit_id AS id", {"i": it})
                    ids = {r["id"] for r in recs}
                    got = entry(d, ft_query, ids, k=per, pool=n_units, vec=vec)
                    slot += [u for u, _ in got if u not in s40 and u not in slot]
            head = p1.unit_ids + slot
            sh = set(head)
            packs[q["id"]] = {"route": cats, "items": items or [], "items_parallel": items_all if parallel else [], "item_slot": slot, "pack40": p1.unit_ids, "roles": {i.unit_id: i.role for i in p1_items},
                              "fill61": head + [u for u, _ in ranked if u not in sh][:max(0, 61 - len(head))],
                              "b1_61": [u for u, _ in ranked[:61]],
                              # 범위 없는 flat 61(라우팅 범위만 끔 — 질의 재작성·hybrid·예산은 b1_61과 같음, analyze/needed_gold.py cmd_packs와 같은 식). 최종 평가용(12-04)
                              "noroute61": [u for u, _ in entry(d, ft_query, None, k=61, pool=400, vec=vec)]}
    finally:
        d.close()
    (RK / f"packs_v2eval_{tag}.json").write_text(json.dumps({"graph": graph, "parallel": parallel, "packs": packs}, ensure_ascii=False), encoding="utf-8")
    return packs


def report(packs: dict, tag: str) -> None:
    qs, explicit, needed = load_gold()
    packs = canon(packs)
    for name, gold in (("명시 근거", explicit), ("필요 근거", needed)):
        total = sum(len(g) for g in gold.values())
        print(f"\n[{tag}] {name} (근거 {total})")
        print(f"  {'조건':8} {'재현':>10} {'전부 포함':>9} {'근거 1개':>9} {'근거 2개+':>9} {'크기 중앙값':>6}")
        for c in CONDS:
            hit = sum(len(gold[i] & set(packs[i][c])) for i in gold)
            full = [i for i in gold if gold[i] <= set(packs[i][c])]
            one = [i for i in gold if len(explicit[i]) == 1]
            many = [i for i in gold if len(explicit[i]) >= 2]
            print(f"  {c:8} {hit:>4}/{total} {len(full):>6}/{len(gold)} {sum(i in full for i in one):>6}/{len(one)} "
                  f"{sum(i in full for i in many):>6}/{len(many)} {statistics.median(len(packs[i][c]) for i in gold):>8.0f}")
    b2 = sum(sum(u.startswith(("stdg-b2-", "stdr-")) for u in p["fill61"]) for p in packs.values())
    print(f"\n  fill61 묶음 안의 별표 Ⅱ 단위(조각 또는 복원 행) 합계 {b2}, 품목 판별된 문항 {sum(bool(p['items']) for p in packs.values())}")
    par = {i: p for i, p in packs.items() if p.get("items_parallel")}
    if par:
        with (ROOT / "data" / "item_categories.csv").open(encoding="utf-8-sig") as f:
            names = {r["item_id"]: r["name"] for r in csv.DictReader(f)}
        slot_q = [i for i, p in packs.items() if p.get("item_slot")]
        print(f"  병행 검색: 품목이 판별된 문항 {len(par)}/{len(packs)} (그중 거래 유형으로만 라우팅돼 업종 자리가 새로 생긴 문항 {len(slot_q)}), "
              f"업종 자리에 든 단위 합계 {sum(len(packs[i]['item_slot']) for i in slot_q)}")
        print("  | qid | 라우팅 | 판별된 품목 | 업종 자리 단위 수 | 필요 근거 중 업종 자리로 든 것 |")
        print("  |---|---|---|---|---|")
        for i, p in sorted(par.items()):
            hit = sorted(needed.get(i, set()) & set(p.get("item_slot", [])))
            print(f"  | {i} | {','.join(p['route'])} | {', '.join(x + '(' + names.get(x, '?') + ')' for x in p['items_parallel'])} | {len(p.get('item_slot', []))} | {' '.join(hit)} |")


def compare(a: str, b: str) -> None:
    _, explicit, needed = load_gold()
    pa = json.loads((RK / f"packs_v2eval_{a}.json").read_text(encoding="utf-8"))["packs"]
    pb = json.loads((RK / f"packs_v2eval_{b}.json").read_text(encoding="utf-8"))["packs"]
    pa, pb = canon(pa), canon(pb)
    for c in CONDS:
        print(f"\n[{c}] {a} → {b}")
        for name, gold in (("명시", explicit), ("필요", needed)):
            lost = [(i, u) for i in gold for u in sorted(gold[i]) if u in pa[i][c] and u not in pb[i][c]]
            won = [(i, u) for i in gold for u in sorted(gold[i]) if u not in pa[i][c] and u in pb[i][c]]
            print(f"  {name} 근거: 밀려남 {len(lost)} {lost}  새로 듦 {len(won)} {won}")
        changed = [i for i in pa if set(pa[i][c]) != set(pb[i][c])]
        print(f"  묶음 구성이 달라진 문항 {len(changed)}/{len(pa)}: {changed}")
        for i in changed:
            out = [u for u in pa[i][c] if u not in pb[i][c]]
            inn = [u for u in pb[i][c] if u not in pa[i][c]]
            print(f"    {i}: 빠짐 {len(out)}(별표 조각 {sum(u.startswith('stdg-b2-') for u in out)}) / 듦 {len(inn)}(복원 행 {sum(u.startswith('stdr-') for u in inn)})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", choices=["v1", "v2"])
    ap.add_argument("--tag")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--parallel", action="store_true", help="(2) 거래 유형 + 품목 기준 병행 검색(업종 기준 자리 8). fill61에만 적용, b1_61은 그대로")
    ap.add_argument("--set", default="dev", choices=["dev", "heldout", "final", "cases"], help="final = 최종 48(12-04 봉인 해제 뒤), cases = 새 세트(소비자원 피해구제사례 30, 12-05)")
    a = ap.parse_args()
    global SET
    SET = a.set
    if a.compare:
        compare(*a.compare)
        return 0
    packs = build(a.graph, a.tag, a.parallel)
    report(packs, a.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
