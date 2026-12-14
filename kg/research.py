#!/usr/bin/env python3
"""검증 루프의 재검색 1회 (11-16 설계 메모 → 11-17 저자 결정으로 2차 묶음 구성 개정).

v1 (11-16, research_pack): 신호 A = 재작성 용어(+검증기 부족 용어), 신호 B = 범위 완화(밖 순위 ×1.5)를 합산 1회,
    2차 묶음 = keep + 새 조 진입(1차와 같은 선택 규칙) + 확장. 개발 42 누락 21문항 중 회수 2 → 기각.
    누락 29개의 15개는 질의·범위가 아니라 '선택 규칙' 문제(조는 있는데 항이 잘림 5, 상위 60위인데 조 선택에서 밀림 10)였다.

v2 (11-17, research_pack2): 2차 묶음을 1차와 '다른 선택 규칙'으로 만든다. 예산 40, 우선순위 순으로 채운다.
    ⓪ keep        1차 답변이 인용한 핵심 근거(평가에서는 1차 진입 상위 KEEP개로 근사) — 유지
    ① 조 완성     1차 묶음에 든 조의 나머지 항·호(단서 제외, 숫자 순). keep이 든 조 → 1차 진입 순. 품목표는 같은 품목의 다음 순위 행.
    ② 새 조 진입  1차 묶음에 없던 조만, 법령 N_NEW_STATUTE개·고시 N_NEW_RULE개, 조마다 형제 항 PER_ARTICLE개
    ③ 범위 완화   ②의 후보는 전체 코퍼스에서 받되, 1차 범위 밖은 고시·기준 단위(법 level 3 또는 criterion·annex)만 허용,
                  순위 ×OUT_WEIGHT. 법률 조항의 범위 밖(라우팅 오류)은 재라우팅 몫 → 11-17 저자 보류, 한계로 기록.
    ④ 확장        남은 예산은 ⓪·②의 관계 확장(expand)으로.
    신호 A(질의)는 1차 재작성 용어 + extra_terms(검증기 missing_terms 또는 사전 추정 용어). 벡터는 질문+쟁점+판단+용어.

    research_pack2(driver, question, info, cats, items, first_pack, keep_units, extra_terms=[...], claim="...")
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieve import (LUCENE_SPECIAL, Item, Pack, article_entries, embed_query, expand, fill_text,  # noqa: E402
                      natural_key, scope_ids)

OUT_WEIGHT = 1.5      # 1차 범위 밖 후보의 순위 가중 (범위를 완전히 버리지는 않는다)
N_NEW_STATUTE = 6     # ② 새 법령 조 수 (1차는 4)
N_NEW_RULE = 2        # ② 새 고시·기준 조 수
PER_ARTICLE = 3       # ② 새 조마다 형제 항 (1차는 4)
CAP_COMPLETE = 8      # ① 조 완성 단위 상한
CAP_NEW = 20          # ② 새 조 진입 단위 상한
PER_ITEM_MORE = 4     # ① 품목표 한 품목에서 더 넣는 행 수

_RULE_UNITS: set[str] | None = None


def rule_units(driver) -> set[str]:
    """고시·기준 단위(법 level 3, 또는 criterion·annex 종류) — ③ 범위 완화에서 범위 밖이라도 허용하는 집합."""
    global _RULE_UNITS
    if _RULE_UNITS is None:
        recs, _, _ = driver.execute_query(
            """MATCH (l:Law)-[:HAS_ARTICLE]->(:Article)-[:HAS_UNIT]->(u:Unit)
               WHERE l.level > 2 OR u.kind IN ['criterion', 'annex'] RETURN u.unit_id AS id""")
        _RULE_UNITS = {r["id"] for r in recs}
    return _RULE_UNITS


def entry_relaxed(driver, query: str, vec: list[float], scope_in: set[str] | None, k: int = 60,
                  pool: int = 400, out_weight: float = OUT_WEIGHT,
                  allow_out: set[str] | None = None) -> list[tuple[str, float]]:
    """전체 코퍼스에서 fulltext·vector 후보를 받아, 1차 범위 안이면 순위 그대로, 밖이면 순위 × out_weight로 RRF.
    allow_out을 주면 범위 밖 후보는 그 집합에 든 것만 쓴다(③: 고시·기준만)."""
    ranks: dict[str, float] = {}
    q = LUCENE_SPECIAL.sub(" ", query).strip() or "소비자"
    recs, _, _ = driver.execute_query(
        """CALL db.index.fulltext.queryNodes('unit_text', $q, {limit: $pool}) YIELD node, score
           RETURN node.unit_id AS id ORDER BY score DESC""", {"q": q, "pool": pool})
    lists = [[r["id"] for r in recs]]
    recs, _, _ = driver.execute_query(
        """CALL db.index.vector.queryNodes('unit_embedding', $pool, $v) YIELD node, score
           RETURN node.unit_id AS id ORDER BY score DESC""", {"v": vec, "pool": pool})
    lists.append([r["id"] for r in recs])
    for lst in lists:
        r = 0
        for uid in lst:
            inside = scope_in is None or uid in scope_in
            if not inside and allow_out is not None and uid not in allow_out:
                continue
            eff = r if inside else r * out_weight
            ranks[uid] = ranks.get(uid, 0) + 1 / (60 + eff)
            r += 1
    return sorted(ranks.items(), key=lambda x: -x[1])[:k]


def doc_of_units(driver, ids: list[str], item_of: dict[str, str] | None = None) -> dict[str, str]:
    recs, _, _ = driver.execute_query(
        "MATCH (a:Article)-[:HAS_UNIT]->(u:Unit) WHERE u.unit_id IN $ids RETURN u.unit_id AS id, a.doc_id AS doc",
        {"ids": ids})
    return {r["id"]: (item_of or {}).get(r["id"], r["doc"]) for r in recs}


def complete_articles(driver, first_units: list[str], doc_order: list[str], doc_of: dict[str, str],
                      ranked_in_scope: list[str], cap: int = CAP_COMPLETE, per_item_more: int = PER_ITEM_MORE) -> list[str]:
    """① 조 완성. doc_order 순으로, 1차 묶음에 없는 그 조의 항 단위(본문·항·항 없는 조의 호, 단서 제외)를 숫자 순으로.
    품목표(item-*)·기준·별표 조는 같은 조의 검색 순위 상위 행 중 1차에 없는 것 per_item_more개."""
    have = set(first_units)
    docs = [d for d in doc_order if not d.startswith("item-")]
    recs, _, _ = driver.execute_query(
        """MATCH (a:Article)-[:HAS_UNIT]->(u:Unit) WHERE a.doc_id IN $docs
             AND (u.kind IN ['article', 'body', 'paragraph'] OR EXISTS { (u)-[:SUB_OF]->(:Unit {kind: 'body'}) })
           RETURN a.doc_id AS doc, u.unit_id AS id, u.kind AS kind""", {"docs": docs})
    paras: dict[str, list[str]] = {}
    for r in recs:
        paras.setdefault(r["doc"], []).append(r["id"])
    # 기준·별표 조(행이 수십~수천 개)는 숫자 순이 아니라 검색 순위로
    recs, _, _ = driver.execute_query(
        "MATCH (u:Unit) WHERE u.unit_id IN $ids AND u.kind IN ['criterion', 'annex'] RETURN u.unit_id AS id",
        {"ids": first_units})
    scored_docs = {doc_of.get(r["id"]) for r in recs}
    out: list[str] = []
    for doc in doc_order:
        if len(out) >= cap:
            break
        if doc.startswith("item-") or doc in scored_docs:
            more = [u for u in ranked_in_scope if doc_of.get(u) == doc and u not in have and u not in out][:per_item_more]
        else:
            more = [u for u in sorted(paras.get(doc, []), key=natural_key) if u not in have and u not in out]
        out += more[:cap - len(out)]
    return out


def research_pack2(driver, question: str, info: dict, cats: list[str] | None, items: list[str] | None,
                   first_pack: Pack, keep_units: list[str], extra_terms: list[str] | None = None, claim: str = "",
                   budget: int = 40, pool: int = 400, n_new_statute: int = N_NEW_STATUTE, n_new_rule: int = N_NEW_RULE,
                   per_article: int = PER_ARTICLE, cap_complete: int = CAP_COMPLETE, cap_new: int = CAP_NEW,
                   relax: bool = True, append: bool = False, extra_budget: int = 20) -> Pack:
    """재검색 1회(v2). first_pack = 1차 묶음(조 완성·새 조 판별에 씀), keep_units = 1차 답변이 인용한 핵심 근거.
    append=True(덧붙이기 방식): 1차 묶음을 전부 유지하고 그 위에 extra_budget개까지만 더한다(밀려남 0, 묶음 최대 40+extra_budget).
    append=False(교체 방식): keep만 유지하고 나머지는 새로 채운다(묶음 budget)."""
    if append:
        keep_units = list(dict.fromkeys(first_pack.unit_ids + list(keep_units)))
        budget = len(keep_units) + extra_budget
    terms = list(dict.fromkeys([*(info.get("keywords") or []), *(extra_terms or [])]))
    ft_query = " ".join(terms) or question
    vec = embed_query(f"{question}\n쟁점: {info.get('issue', '')}\n판단: {claim}\n용어: {', '.join(terms)}".strip())
    items = items if cats and "dispute_standard" in cats else None
    scope_in = scope_ids(driver, cats, items) if cats is not None else None
    item_of = None
    if items:
        recs, _, _ = driver.execute_query(
            "MATCH (c:Category)-[:APPLIES_TO]->(u:Unit) WHERE c.category_id IN $items "
            "RETURN u.unit_id AS id, c.category_id AS item", {"items": items})
        item_of = {r["id"]: r["item"] for r in recs}
    allow_out = rule_units(driver) if relax else set()
    ranked = entry_relaxed(driver, ft_query, vec, scope_in, k=pool, pool=pool, allow_out=allow_out)
    ranked_ids = [u for u, _ in ranked]
    in_scope_ranked = [u for u in ranked_ids if scope_in is None or u in scope_in]

    first_units = first_pack.unit_ids
    doc_of = doc_of_units(driver, list(dict.fromkeys(first_units + ranked_ids + keep_units)), item_of)
    first_docs = {doc_of[u] for u in first_units if u in doc_of}
    # ① 조 완성 — keep이 든 조부터, 그 뒤 1차 진입 순
    doc_order = list(dict.fromkeys([doc_of[u] for u in keep_units if u in doc_of] +
                                   [doc_of[u] for u in first_pack.entries if u in doc_of] +
                                   [doc_of[u] for u in first_units if u in doc_of]))
    completed = complete_articles(driver, first_units, doc_order, doc_of, in_scope_ranked, cap=cap_complete)
    # ② 새 조 진입 — 1차 묶음의 조는 제외
    fresh = [(u, s) for u, s in ranked if doc_of.get(u) not in first_docs][:60]
    new_entries = article_entries(driver, fresh, m=n_new_statute, per_article=per_article, m_rule=n_new_rule,
                                  item_of=item_of)[:cap_new]
    # 합치기: keep → 조 완성 → 새 조, 예산 안에서. 남는 예산은 확장이 채운다.
    merged: list[tuple[str, float]] = []
    seen: set[str] = set()
    tiers = {}
    for tier, lst in (("1차 핵심 근거 유지", [(u, 1.0) for u in keep_units]),
                      ("조 완성", [(u, 0.9) for u in completed]),
                      ("새 조 진입", new_entries)):
        for u, s in lst:
            if u not in seen and len(merged) < budget:
                seen.add(u)
                merged.append((u, s))
                tiers[u] = tier
    pack_items = expand(driver, merged, budget=budget)
    for it in pack_items:
        if it.unit_id in tiers:
            it.via = tiers[it.unit_id] if not (append and it.unit_id in set(first_pack.unit_ids)) else "1차 묶음 유지"
    fill_text(driver, pack_items)
    return Pack(question, cats or [], [u for u, _ in merged], pack_items)


# ---------------------------------------------------------------------------------------------------- v1 (기록용)
def research_pack(driver, question: str, info: dict, cats: list[str] | None, items: list[str] | None,
                  keep_units: list[str], extra_terms: list[str] | None = None, claim: str = "",
                  k: int = 8, budget: int = 40, pool: int = 400) -> Pack:
    """v1(11-16): 1차와 같은 선택 규칙으로 새 진입 + 확장. 개발 42 회수 2/21 → 기각. 기록용으로 남긴다."""
    terms = list(dict.fromkeys([*(info.get("keywords") or []), *(extra_terms or [])]))
    ft_query = " ".join(terms) or question
    vec = embed_query(f"{question}\n쟁점: {info.get('issue', '')}\n판단: {claim}\n용어: {', '.join(terms)}".strip())
    items = items if cats and "dispute_standard" in cats else None
    scope_in = scope_ids(driver, cats, items) if cats is not None else None
    ranked = entry_relaxed(driver, ft_query, vec, scope_in, k=60, pool=pool)
    item_of = None
    if items:
        recs, _, _ = driver.execute_query(
            "MATCH (c:Category)-[:APPLIES_TO]->(u:Unit) WHERE c.category_id IN $items "
            "RETURN u.unit_id AS id, c.category_id AS item", {"items": items})
        item_of = {r["id"]: r["item"] for r in recs}
    new_entries = article_entries(driver, ranked, m=max(3, k // 2), m_rule=2, item_of=item_of)
    kept = [(u, 1.0) for u in keep_units]
    merged = kept + [(u, s) for u, s in new_entries if u not in set(keep_units)]
    pack_items = expand(driver, merged, budget=budget)
    for it in pack_items:
        if it.unit_id in set(keep_units):
            it.via = "1차 핵심 근거 유지"
    fill_text(driver, pack_items)
    return Pack(question, cats or [], [u for u, _ in merged], pack_items)
