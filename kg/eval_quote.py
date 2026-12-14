#!/usr/bin/env python3
"""예상 질문 색인(QuOTE) — 검색만 측정 (12-07 사후 탐색, docs/quote_v1.md). 생성·채점 없음, Anthropic 호출 없음.

    NEO4J_URI=bolt://localhost:7688 python kg/eval_quote.py            # 세 세트 × QuOTE 끔/켬

v2-final-b 검색 경로(rag/v2_online.build_inputs: 라우팅 analyze v2, 품목 판별 i4·gpt-4o, fill61 + 업종 자리)를 그대로 쓰고,
retrieve.entry의 벡터 검색만 kg/quote.install로 바꿔 끼운다(끔 = 단위 벡터만 정확 코사인, 켬 = 단위 + 예상 질문, 원 단위 기준 중복 제거).
- 평가 실행과 같이 범위 판별 분기는 끈다(scope = in_scope로 고정). 라우팅·품목 판별은 캐시, 질문 임베딩은 파일에 고정해 끔·켬이 같은 벡터를 쓴다.
- 지표: 명시 근거 재현(칸 수, 'a|b'는 하나면 충족, 별표 Ⅱ 조각 ↔ 복원 단위 대응 인정 — analyze/cases_failure.py와 같은 셈)·전부 포함(근거 있는 문항),
  근거 1개 / 2개+ 분리, 개발은 필요 근거(/124)도, 새 세트는 말뭉치 안/밖(data/v2/cases_subsets.csv)으로 나눈다.
출력: results/kg/packs_quote_<세트>_<off|on>.json, results/kg/eval_quote.json, results/kg/report_quote.md.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg"), str(ROOT / "analyze")]
RK = ROOT / "results" / "kg"
os.environ.setdefault("ITEM_VERSION", "i4")
os.environ.setdefault("ITEM_MODEL", "gpt-4o")
assert os.environ.get("NEO4J_URI", "").endswith("7688"), "v2 그래프(bolt 7688)에서만"

from gold_ids import alts  # noqa: E402

SETS = [("dev", "개발 42", "questions_faq.jsonl", "packs_v2eval_m5o"),
        ("final", "최종 48", "questions_final.jsonl", "packs_v2eval_fm5o"),
        ("cases", "새 세트 30", "questions_cases.jsonl", "packs_v2eval_cm5o")]
MAP_OVERRIDE = {"stdg-b2-246": {"stdr-item-04-11-r27"}}  # paper_tables_final.py와 같다


def restore_maps():
    new_of, old_of = defaultdict(set), defaultdict(set)
    for r in csv.DictReader((ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig")):
        for o in r["old_ids"].split():
            new_of[o].add(r["new_id"])
            old_of[r["new_id"]].add(o)
    new_of.update(MAP_OVERRIDE)
    return new_of, old_of


NEW_OF, OLD_OF = restore_maps()


def hit(tok: str, pool: set) -> bool:
    return any(u in pool or bool(NEW_OF.get(u, set()) & pool) or bool(OLD_OF.get(u, set()) & pool) for u in alts(tok))


def needed_dev() -> dict[str, list[str]]:
    return {r["qid"]: r["필요 근거"].split() for r in csv.DictReader((ROOT / "data" / "v2" / "needed_gold_dev.csv").open(encoding="utf-8-sig"))}


def recall(qids: list[str], gold: dict[str, list[str]], packs: dict[str, set], explicit: dict[str, list[str]]) -> dict:
    with_g = [i for i in qids if gold.get(i)]
    tot = sum(len(gold[i]) for i in with_g)
    h = sum(hit(t, packs[i]) for i in with_g for t in gold[i])
    full = {i for i in with_g if all(hit(t, packs[i]) for t in gold[i])}
    one = [i for i in with_g if len(explicit.get(i) or []) == 1]
    many = [i for i in with_g if len(explicit.get(i) or []) >= 2]
    return {"hit": h, "total": tot, "full": len(full), "n": len(with_g), "full_one": len(full & set(one)), "n_one": len(one),
            "full_many": len(full & set(many)), "n_many": len(many), "full_ids": sorted(full)}


def fmt(r: dict) -> str:
    if not r["total"]:
        return "해당 없음"
    return (f"{r['hit']}/{r['total']} ({r['hit'] / r['total']:.1%}) · 전부 {r['full']}/{r['n']}"
            f" (1개 {r['full_one']}/{r['n_one']} · 2개+ {r['full_many']}/{r['n_many']})")


def main() -> int:
    import quote as QT
    import retrieve as R
    from build_graph import connect

    import pipeline.scope as PS
    from rag.v2_online import build_inputs
    PS.llm_scope = lambda text, *a, **k: {"scope": "in_scope"}  # 평가 실행과 같이 범위 판별 분기 끔
    QT.memo_embed_query()
    d = connect()
    results, packs_all = {}, {}
    try:
        ids, _ = QT.unit_vectors(d)
        owners, QV = QT.embed(ids)
        print(f"단위 {len(ids)}, 예상 질문 {len(owners)} (질문이 있는 단위 {len(set(owners))})", flush=True)
        orig_entry = R.entry
        for mode in ("off", "on"):
            R.entry = orig_entry
            QT.install(d, use_quote=(mode == "on"), quote_owners=owners, QV=QV)
            for key, name, qf, stored in SETS:
                qs = [json.loads(l) for l in (ROOT / "data" / "v2" / qf).open(encoding="utf-8") if l.strip()]
                sp = json.loads((RK / f"{stored}.json").read_text(encoding="utf-8"))["packs"]
                qs = [q for q in qs if q["id"] in sp]
                packs = {}
                for q in qs:
                    out = build_inputs(d, q["question"], q.get("background", ""), parallel=False)
                    packs[q["id"]] = {"unit_ids": out["unit_ids"], "item_slot": out["item_slot"], "categories": out["categories"], "items": out["items"]}
                (RK / f"packs_quote_{key}_{mode}.json").write_text(json.dumps({"graph": "v2", "quote": mode == "on", "packs": packs}, ensure_ascii=False), encoding="utf-8")
                packs_all[(key, mode)] = packs
                print(f"  {mode} {name} 완료", flush=True)
    finally:
        d.close()

    L = ["# 예상 질문 색인(QuOTE) — 검색만 측정 (사후 탐색)", "",
         "> 세 세트를 모두 연 뒤의 사후 탐색이다. 생성·채점은 하지 않았다. 예상 질문은 gpt-4o-mini가 말뭉치 단위만 보고 만든 AI 생성물이다.", "",
         "| 세트 | 지표 | 저장 묶음(v2-final) | QuOTE 끔(다시 계산) | QuOTE 켬 |", "|---|---|---|---|---|"]
    sub = {r["qid"]: r["하위 집합"] for r in csv.DictReader((ROOT / "data" / "v2" / "cases_subsets.csv").open(encoding="utf-8-sig"))}
    for key, name, qf, stored in SETS:
        qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "v2" / qf).open(encoding="utf-8") if l.strip()}
        sp = json.loads((RK / f"{stored}.json").read_text(encoding="utf-8"))["packs"]
        qids = [i for i in qs if i in sp]
        explicit = {i: list(qs[i]["contexts"]) for i in qids}
        P = {"stored": {i: set(sp[i]["fill61"]) | set(sp[i].get("item_slot") or []) for i in qids},
             "off": {i: set(packs_all[(key, "off")][i]["unit_ids"]) for i in qids},
             "on": {i: set(packs_all[(key, "on")][i]["unit_ids"]) for i in qids}}
        rows = [("명시 근거", qids, explicit)]
        if key == "dev":
            rows.append(("필요 근거", qids, needed_dev()))
        if key == "cases":
            rows += [("명시 근거 · 말뭉치 안", [i for i in qids if sub.get(i) == "말뭉치 안"], explicit),
                     ("명시 근거 · 말뭉치 밖", [i for i in qids if sub.get(i) == "말뭉치 밖"], explicit)]
        for label, ids_, gold in rows:
            res = {m: recall(ids_, gold, P[m], explicit) for m in P}
            results[f"{key}:{label}"] = res
            L.append(f"| {name} | {label} | {fmt(res['stored'])} | {fmt(res['off'])} | {fmt(res['on'])} |")
        # 묶음 변화
        changed = [i for i in qids if P["off"][i] != P["on"][i]]
        overlap = statistics.mean(len(P["off"][i] & P["on"][i]) / max(1, len(P["off"][i])) for i in qids)
        same_off = sum(P["off"][i] == P["stored"][i] for i in qids)
        lost = sorted({(i, t) for i in qids for t in explicit[i] if hit(t, P["off"][i]) and not hit(t, P["on"][i])})
        gained = sorted({(i, t) for i in qids for t in explicit[i] if not hit(t, P["off"][i]) and hit(t, P["on"][i])})
        results[f"{key}:change"] = {"changed": len(changed), "n": len(qids), "overlap_mean": overlap, "off_equals_stored": same_off,
                                     "gained": gained, "lost": lost,
                                     "size_median_off": statistics.median(len(P["off"][i]) for i in qids),
                                     "size_median_on": statistics.median(len(P["on"][i]) for i in qids)}
    L += ["", "## 묶음 변화", "", "| 세트 | 끔 = 저장 묶음인 문항 | 끔 ↔ 켬 묶음이 달라진 문항 | 평균 겹침(끔 기준) | 크기 중앙값 끔/켬 | 새로 든 명시 근거 | 밀려난 명시 근거 |", "|---|---|---|---|---|---|---|"]
    for key, name, _, _ in SETS:
        c = results[f"{key}:change"]
        g = ", ".join(f"{i} {t}" for i, t in c["gained"]) or "없음"
        lo = ", ".join(f"{i} {t}" for i, t in c["lost"]) or "없음"
        L.append(f"| {name} | {c['off_equals_stored']}/{c['n']} | {c['changed']}/{c['n']} | {c['overlap_mean']:.1%} | {c['size_median_off']}/{c['size_median_on']} | {g} | {lo} |")
    (RK / "eval_quote.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    (RK / "report_quote.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
