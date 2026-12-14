#!/usr/bin/env python3
"""품목 판별 모델 비교(12-04 저자 지시) — 검색만, 새 호출 없음(저장된 묶음과 호출 기록을 읽는다). 개발 42 전용.

    python analyze/item_model_compare.py --base m3 --tags m5o,m5h [--out results/kg/report_item_model_1205.txt]

묶음은 kg/build_parallel_packs.py --item-version i4 --item-model <모델> --tag <tag>로 만든 것. base = 기존 i3·gpt-4o-mini 묶음.
보고: 기준 품목 17문항 중 맞음, 맞던 문항 유지, 고쳐질 5문항, 필요 근거 재현(/124), 밀려난 명시 근거, 기준 품목 없는 문항 중 판별이 달라진 수,
      1·2단계 호출 시간(호출 기록 results/call_log.jsonl — 그 모델 호출 중 입력이 가장 긴 것의 90% 이상을 1단계로 본다), 문항당 비용.
판별은 AI(각 모델), 분류는 코드.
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
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]
RK = ROOT / "results" / "kg"
TARGET = ["kca_0372", "kca_0852", "kca_0859", "kca_0864", "kca_0869"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="m3")
    ap.add_argument("--tags", default="m5o,m5h")
    ap.add_argument("--out", default="results/kg/report_item_model_1205.txt")
    a = ap.parse_args()
    os.environ["NEO4J_URI"] = "bolt://localhost:7688"
    import eval_v2 as E
    from build_graph import connect
    d = connect()
    try:
        recs, _, _ = d.execute_query("MATCH (c:Category {kind:'item'})-[:APPLIES_TO]->(u:Unit) RETURN u.unit_id AS u, collect(c.category_id) AS cs")
    finally:
        d.close()
    u2i = {r["u"]: set(r["cs"]) for r in recs}
    names = {r["item_id"]: r["name"][:12] for r in csv.DictReader((ROOT / "data" / "item_categories.csv").open(encoding="utf-8-sig"))}
    qs, explicit, needed = E.load_gold()
    raw = {r["qid"]: r["필요 근거"].split() for r in csv.DictReader((ROOT / "data" / "v2" / "needed_gold_dev.csv").open(encoding="utf-8-sig"))}
    gold = {i: set().union(*[u2i.get(u, set()) for t in toks for u in t.split("|")]) for i, toks in raw.items()}
    tags = [a.base] + a.tags.split(",")
    files = {t: json.loads((RK / f"packs_v2eval_{t}.json").read_text(encoding="utf-8")) for t in tags}
    P = {t: files[t]["packs"] for t in tags}

    def used(p: dict) -> list[str]:
        return p["items"] if "dispute_standard" in p["route"] else p["items_parallel"]
    logs = [json.loads(l) for l in (ROOT / "results" / "call_log.jsonl").open(encoding="utf-8") if l.strip()]
    base_ok = [i for i in gold if gold[i] and gold[i] & set(used(P[a.base][i]))]
    cb = E.canon(P[a.base])
    out = [f"품목 판별 모델 비교 — 개발 42, 검색만(생성·채점 없음). 판별은 AI(각 모델), 분류는 코드. 기준 = 묶음 {a.base}(i3 · gpt-4o-mini)", ""]
    rows = []
    for t in tags:
        model = files[t].get("item_model", "gpt-4o-mini")
        p, c = P[t], E.canon(P[t])
        ok = [i for i in gold if gold[i] and gold[i] & set(used(p[i]))]
        lost = [(i, u) for i in explicit for u in sorted(explicit[i]) if u in cb[i]["fill61"] and u not in c[i]["fill61"]]
        nog = [i for i in gold if not gold[i] and used(p[i]) != used(P[a.base][i])]
        chg = [i for i in p if set(p[i]["fill61"]) != set(P[a.base][i]["fill61"])]
        mine = [r for r in logs if r.get("stage") in ("retrieve._ask_json", "retrieve._item_chat_json") and r.get("model") == model and r.get("ok") and r.get("script") in ("build_parallel_packs.py", "build_m4o.py")] if t != a.base else []
        cut = 0.9 * max((r["in"] for r in mine), default=0)  # 1단계 프롬프트(묶음 19개 전부)가 가장 길고 길이가 거의 같다
        s1 = [r["seconds"] for r in mine if r["in"] >= cut]
        s2 = [r["seconds"] for r in mine if r["in"] < cut]
        cost = [r["cost_usd"] or 0 for r in mine]
        c1 = statistics.mean(r["cost_usd"] or 0 for r in mine if r["in"] >= cut) if s1 else 0
        c2 = statistics.mean(r["cost_usd"] or 0 for r in mine if r["in"] < cut) if s2 else 0
        rows.append((t, model, ok, lost, nog, chg, s1, s2, c1 + c2))
        out += [f"[{t}] 판 {files[t].get('item_version', 'i3')} · 모델 {model}",
                f"  기준 품목 17문항 중 맞음 {len(ok)}/{sum(bool(g) for g in gold.values())}  맞던 {len(base_ok)}문항 유지 {sum(i in ok for i in base_ok)}/{len(base_ok)}"
                f"  고쳐질 5문항 {sum(i in ok for i in TARGET)}/5 {[i for i in TARGET if i in ok]}",
                f"  필요 근거 재현 {sum(len(needed[i] & set(c[i]['fill61'])) for i in needed)}/{sum(map(len, needed.values()))}"
                f"  명시 근거 재현 {sum(len(explicit[i] & set(c[i]['fill61'])) for i in explicit)}/{sum(map(len, explicit.values()))}  밀려난 명시 근거 {len(lost)} {lost}",
                f"  기준 품목 없는 25문항 중 판별이 달라진 수 {len(nog)} {nog}",
                f"  묶음이 달라진 문항 {len(chg)}, 업종 자리 단위 합계 {sum(len(x['item_slot']) for x in p.values())}"]
        if mine:
            out.append(f"  호출 시간(초) 1단계 중앙값 {statistics.median(s1):.2f}·최대 {max(s1):.2f} (n={len(s1)}) / 2단계 중앙값 {statistics.median(s2):.2f}·최대 {max(s2):.2f} (n={len(s2)})"
                       f"  문항당 비용(1단계 + 2단계 평균) ${c1 + c2:.4f}  기록된 호출 합 ${sum(cost):.3f}")
        out.append("")
    out += ["문항별(기준과 판별이 다른 문항만)", "| 문항 | 기준 품목 | " + " | ".join(tags) + " |", "|---|---|" + "---|" * len(tags)]
    for q in qs:
        i = q["id"]
        us = [used(P[t][i]) for t in tags]
        if any(u != us[0] for u in us):
            out.append(f"| {i} | {', '.join(names[x] for x in sorted(gold[i])) or '–'} | " + " | ".join(", ".join(names[x] for x in u) or "없음" for u in us) + " |")
    text = "\n".join(out)
    (ROOT / a.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
