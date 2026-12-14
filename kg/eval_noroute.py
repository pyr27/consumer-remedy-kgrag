#!/usr/bin/env python3
"""거래 유형 라우팅 범위만 끈 검색 측정 (12-07 저자 지시). 생성 없음, 모델 호출 없음.

    NEO4J_URI=bolt://localhost:7688 python kg/eval_noroute.py

v2-final-b 검색 경로에서 범위만 끈다:
  - 진입: 범위 없음(scope=None). 질의 재작성(analyze)은 라우팅 캐시에서 읽고, 쓰는 것은 키워드·쟁점뿐이다(범위로는 쓰지 않음).
  - 조 단위 진입(법령 조 4·고시 조 2, 형제 항 4) → 관계 확장 예산 40 → 범위 없는 차순위로 61까지 채움(retrieve(..., cats=None, fill=61)).
  - 업종 자리: 저장된 업종 판별(packs_v2eval_<set>m5o의 items_parallel = i4·gpt-4o)을 그대로 쓰고, 61 밖 최대 8(품목 둘이면 4 + 4), 유형별 2행.
    라우팅이 없으므로 품목 기준 라우팅 문항(v2-final에서는 업종 자리 없이 품목 범위로 진입)도 똑같이 업종 자리를 붙인다.
  - 벡터 검색은 kg/quote.install(use_quote=False) = 단위 벡터 정확 코사인(QuOTE 측정의 '끔'과 같은 계산), 질문 벡터는 그때 고정한 파일에서만 읽는다.
  - OpenAI 키를 지운 채 실행한다 — 캐시에 없는 호출이 생기면 실패한다(호출 0 보장).
비교: 저장 묶음(v2-final) · v2-final-b 다시 계산(QuOTE 측정의 끔, results/kg/packs_quote_<set>_off.json) · 라우팅 범위 끔.
출력: results/kg/packs_noroute_<set>.json, results/kg/eval_noroute.json, results/kg/report_noroute.md.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["OPENAI_API_KEY"] = "no-calls"  # 호출 0 보장
os.environ.pop("OPENAI_BASE_URL", None)
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg"), str(ROOT / "analyze")]
RK = ROOT / "results" / "kg"

import eval_quote as EQ  # noqa: E402  (SETS, hit, recall, needed_dev, fmt)

ROUTE_OUT = {"kcase_684": ("684-p2", "전자상거래법", "ecom-"), "kcase_670": ("670-p3·p4", "할부거래법", "inst-")}  # docs/cases_failure_analysis.md 3절 ①


def main() -> int:
    import quote as QT
    import retrieve as R
    from build_graph import connect

    from pipeline.clarify_retrieve import item_rows
    from rag.v2_online import _slot_from_ranked
    cache = {}
    for line in QT.QVEC_CACHE.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            cache[r["k"]] = r["v"]

    def q_embed(text: str):
        return cache[hashlib.sha1((R.EMBED_MODEL + "\n" + text).encode()).hexdigest()]  # 없으면 KeyError — 호출하지 않는다
    R.embed_query = q_embed
    d = connect()
    packs_all = {}
    try:
        QT.install(d, use_quote=False)
        for key, name, qf, stored in EQ.SETS:
            qs = [json.loads(l) for l in (ROOT / "data" / "v2" / qf).open(encoding="utf-8") if l.strip()]
            sp = json.loads((RK / f"{stored}.json").read_text(encoding="utf-8"))["packs"]
            packs = {}
            for q in qs:
                if q["id"] not in sp:
                    continue
                text = f"{q.get('background', '')}\n{q['question']}".strip()
                info = R.analyze(d, text)
                pack = R.retrieve(d, text, None, rewrite=info, by_article=True, fill=61)
                items = sp[q["id"]].get("items_parallel") or []
                slot = _slot_from_ranked(d, items, {it: item_rows(d, text, info, it, 400) for it in items}, set(pack.unit_ids)) if items else []
                packs[q["id"]] = {"unit_ids": pack.unit_ids + slot, "item_slot": slot, "items": items, "route_ignored": info["categories"]}
            (RK / f"packs_noroute_{key}.json").write_text(json.dumps({"graph": "v2", "routing_scope": False, "packs": packs}, ensure_ascii=False), encoding="utf-8")
            packs_all[key] = packs
            print(f"  {name} 완료", flush=True)
    finally:
        d.close()

    sub = {r["qid"]: r["하위 집합"] for r in csv.DictReader((ROOT / "data" / "v2" / "cases_subsets.csv").open(encoding="utf-8-sig"))}
    L = ["# 거래 유형 라우팅 범위만 끈 검색 측정 (12-07, 생성 없음·모델 호출 없음)", "",
         "> 세 세트를 모두 연 뒤의 사후 측정이다. 수치만 적고 판정은 하지 않는다.", "",
         "| 세트 | 지표 | 저장 묶음(v2-final) | v2-final-b 다시 계산 | 라우팅 범위 끔 |", "|---|---|---|---|---|"]
    results = {}
    for key, name, qf, stored in EQ.SETS:
        qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "v2" / qf).open(encoding="utf-8") if l.strip()}
        sp = json.loads((RK / f"{stored}.json").read_text(encoding="utf-8"))["packs"]
        off = json.loads((RK / f"packs_quote_{key}_off.json").read_text(encoding="utf-8"))["packs"]
        qids = [i for i in qs if i in sp]
        explicit = {i: list(qs[i]["contexts"]) for i in qids}
        P = {"stored": {i: set(sp[i]["fill61"]) | set(sp[i].get("item_slot") or []) for i in qids},
             "v2b": {i: set(off[i]["unit_ids"]) for i in qids},
             "noroute": {i: set(packs_all[key][i]["unit_ids"]) for i in qids}}
        rows = [("명시 근거", qids)]
        if key == "cases":
            rows += [("명시 근거 · 말뭉치 안", [i for i in qids if sub.get(i) == "말뭉치 안"]), ("명시 근거 · 말뭉치 밖", [i for i in qids if sub.get(i) == "말뭉치 밖"])]
        for label, ids_ in rows:
            res = {m: EQ.recall(ids_, explicit, P[m], explicit) for m in P}
            results[f"{key}:{label}"] = res
            L.append(f"| {name} | {label} | {EQ.fmt(res['stored'])} | {EQ.fmt(res['v2b'])} | {EQ.fmt(res['noroute'])} |")
        gained = sorted({(i, t) for i in qids for t in explicit[i] if not EQ.hit(t, P["v2b"][i]) and EQ.hit(t, P["noroute"][i])})
        lost = sorted({(i, t) for i in qids for t in explicit[i] if EQ.hit(t, P["v2b"][i]) and not EQ.hit(t, P["noroute"][i])})
        results[f"{key}:change"] = {"gained": gained, "lost": lost}
        if key == "cases":
            results["cases:per_q"] = {i: {"sub": sub.get(i), "gold": explicit[i], "v2b": [EQ.hit(t, P["v2b"][i]) for t in explicit[i]],
                                          "noroute": [EQ.hit(t, P["noroute"][i]) for t in explicit[i]]} for i in qids}
    L += ["", "## 다시 계산(v2-final-b) → 라우팅 범위 끔: 명시 근거 변화", "", "| 세트 | 새로 든 명시 근거 | 밀려난 명시 근거 |", "|---|---|---|"]
    for key, name, _, _ in EQ.SETS:
        c = results[f"{key}:change"]
        L.append(f"| {name} | {', '.join(f'{i} {t}' for i, t in c['gained']) or '없음'} ({len(c['gained'])}) | {', '.join(f'{i} {t}' for i, t in c['lost']) or '없음'} ({len(c['lost'])}) |")
    L += ["", "## 새 세트 말뭉치 안: 원인 분석에서 '라우팅 범위 밖'(①)으로 분류된 근거", "",
          "| 문항(요점) | 필요한 법 | 명시 근거 | v2-final-b: 근거 포함 / 그 법 단위 수 | 라우팅 범위 끔: 근거 포함 / 그 법 단위 수 | 끔의 라우팅(무시됨) |", "|---|---|---|---|---|---|"]
    v2b_off = json.loads((RK / "packs_quote_cases_off.json").read_text(encoding="utf-8"))["packs"]
    for i, (pt, law, pre) in ROUTE_OUT.items():
        g = results["cases:per_q"][i]
        n_b = sum(u.startswith(pre) for u in v2b_off[i]["unit_ids"])
        n_n = sum(u.startswith(pre) for u in packs_all["cases"][i]["unit_ids"])
        L.append(f"| {i} ({pt}) | {law} | {' '.join(g['gold'])} | {'들어옴' if all(g['v2b']) else '없음'} / {n_b} | "
                 f"{'**들어옴**' if all(g['noroute']) else '없음'} / {n_n} | {','.join(packs_all['cases'][i]['route_ignored'])} |")
    L += ["", "## 새 세트 문항별 명시 근거 (근거 있는 16문항, ○ = 묶음에 있음)", "", "| 문항 | 하위 | 명시 근거 | v2-final-b | 라우팅 범위 끔 |", "|---|---|---|---|---|"]
    for i, g in results["cases:per_q"].items():
        if g["gold"]:
            L.append(f"| {i} | {g['sub']} | {' '.join(g['gold'])} | {''.join('○' if x else '×' for x in g['v2b'])} | {''.join('○' if x else '×' for x in g['noroute'])} |")
    (RK / "eval_noroute.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    (RK / "report_noroute.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
