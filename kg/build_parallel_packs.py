#!/usr/bin/env python3
"""병행 검색 재측정용 묶음 (12-04 저자 지시). 자동 품목 판별 + 업종 자리를 fill61의 61자리 **밖**에 최대 8, 같은 상위 분쟁유형에서 최대 2행.

    python kg/build_parallel_packs.py --base s3 --tag m3        # v2 복원 그래프(bolt 7688)

저장된 fill61(packs_v2eval_<base>.json)은 그대로 두고 뒤에 업종 기준 행만 더한다(fill61의 단위는 밀려나지 않는다).
  - 품목 판별 = kg/retrieve.route_items(자동, 캐시). 품목 기준으로 라우팅된 문항은 이미 품목 경로를 탔으므로 더하지 않는다(12-02 병행 검색과 같은 규칙).
  - 품목이 둘이면 자리를 반씩(4 + 4). 품목 안 순위는 질의와의 hybrid(pipeline.clarify_retrieve.item_rows), 상위 분쟁유형별 최대 2행(cap_by_type).
출력: results/kg/packs_v2eval_<tag>.json — 키 fill61(= 61 + 업종 자리, 최대 69), item_slot, items_parallel, roles.
개발 42 전용. 호출: 품목 판별(mini, 대부분 캐시)과 질문 임베딩.

    python kg/build_parallel_packs.py --base s3 --tag m4 --item-version i4   # v2 전용 품목 판별 보강(12-04 저자 결정)

--item-version i4: 품목 판별만 i4로 바꾼다. 품목 기준으로 라우팅된 문항은 판별 품목이 base와 달라진 경우에만 그 문항의 fill61을
  kg/eval_v2.py와 같은 방법으로 다시 만든다(달라지지 않은 문항의 fill61은 base 그대로 — 질문 임베딩의 호출 간 흔들림을 섞지 않으려는 것).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]
RK = ROOT / "results" / "kg"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="s3")
    ap.add_argument("--tag", default="m3")
    ap.add_argument("--item-version", default="", choices=["", "i3", "i4"])
    ap.add_argument("--item-model", default="", help="품목 판별 모델(비우면 gpt-4o-mini). 예: gpt-4o, claude-haiku-5-5")
    ap.add_argument("--set", default="dev", choices=["dev", "heldout", "final", "cases"], help="cases = 새 세트(12-05), heldout = 보류 28(12-04 저자 지시: 확인 1회), final = 최종 48(12-04 봉인 해제 뒤)")
    a = ap.parse_args()
    if a.item_version:
        os.environ["ITEM_VERSION"] = a.item_version
    if a.item_model:
        os.environ["ITEM_MODEL"] = a.item_model
    os.environ["NEO4J_URI"] = "bolt://localhost:7688"
    import retrieve as R
    from build_graph import connect

    from pipeline import clarify as C
    from pipeline.clarify_retrieve import cap_by_type, item_rows
    base = json.loads((RK / f"packs_v2eval_{a.base}.json").read_text(encoding="utf-8"))
    qs = [json.loads(l) for l in (ROOT / "data" / "v2" / {"heldout": "questions_heldout.jsonl", "final": "questions_final.jsonl", "cases": "questions_cases.jsonl"}.get(a.set, "questions_faq.jsonl")).open(encoding="utf-8") if l.strip()]
    d = connect()
    packs = {}
    try:
        for q in qs:
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            p = dict(base["packs"][q["id"]])
            routed_std = "dispute_standard" in p["route"]
            g1, items, _ = R.item_route_stages(d, text)
            items = items or []
            p["item_groups"] = g1
            slot: list[str] = []
            if routed_std and items != p.get("items"):
                # 품목 범위가 바뀌었으므로 이 문항의 묶음을 다시 만든다(kg/eval_v2.build와 같은 순서·값)
                info = R.analyze(d, text)
                cats = info["categories"]
                assert cats == p["route"], (q["id"], cats, p["route"])
                kw = info.get("keywords")
                ft_query = " ".join(kw) if kw else text
                vec = R.embed_query(f"{text}\n쟁점: {info.get('issue', '')}\n용어: {', '.join(kw or [])}") if kw else R.embed_query(text)
                item_of = None
                if items:
                    recs, _, _ = d.execute_query("MATCH (c:Category)-[:APPLIES_TO]->(u:Unit) WHERE c.category_id IN $items "
                                                 "RETURN u.unit_id AS id, c.category_id AS item", {"items": items})
                    item_of = {r["id"]: r["item"] for r in recs}
                ranked = R.entry(d, ft_query, R.scope_ids(d, cats, items or None), k=400, pool=400, vec=vec)
                hits = R.article_entries(d, ranked[:60], m=4, per_article=4, m_rule=2, item_of=item_of)
                p1_items = R.expand(d, hits, budget=40)
                R.fill_text(d, p1_items)
                head = [i.unit_id for i in p1_items]
                sh = set(head)
                p.update({"items_before": p.get("items"), "items": items, "pack40": head, "roles": {i.unit_id: i.role for i in p1_items},
                          "fill61": head + [u for u, _ in ranked if u not in sh][:max(0, 61 - len(head))], "b1_61": [u for u, _ in ranked[:61]], "rebuilt": True})
            if items and not routed_std:
                info = R.analyze(d, text)
                have = set(p["fill61"])
                per = C.ITEM_SLOTS // len(items)
                for it in items:
                    ranked = [(u, s) for u, s in item_rows(d, text, info, it, k=400) if u not in have and u not in slot]
                    slot += [u for u, _ in cap_by_type(d, ranked, k=per)]
            p.update({"fill61_base": p["fill61"], "fill61": p["fill61"] + slot, "item_slot": slot, "items_parallel": items})
            packs[q["id"]] = p
            print(f"  {q['id']} {','.join(p['route'])} | 품목 {items} | 업종 자리 {len(slot)}", flush=True)
    finally:
        d.close()
    (RK / f"packs_v2eval_{a.tag}.json").write_text(json.dumps({"graph": "v2", "parallel": True, "slot_outside": True, "type_cap": 2, "item_version": R.ITEM_VERSION, "item_model": R.ITEM_MODEL or R.CHAT_MODEL, "packs": packs}, ensure_ascii=False), encoding="utf-8")
    n = [len(p["item_slot"]) for p in packs.values()]
    print(f"업종 자리가 생긴 문항 {sum(x > 0 for x in n)}/{len(n)}, 단위 합계 {sum(n)}, 묶음 크기 최대 {max(len(p['fill61']) for p in packs.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
