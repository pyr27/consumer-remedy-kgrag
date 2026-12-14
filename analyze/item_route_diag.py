#!/usr/bin/env python3
"""업종(품목) 판별 진단 (12-04 저자 지시). 새 호출 없음 — 라우팅 캐시(results/kg/route_cache.jsonl)만 읽는다(캐시에 없으면 '캐시 없음'으로 적고 호출하지 않는다).

    python analyze/item_route_diag.py [--packs m3] [--out docs/item_route_diag_1205.md]

문항별로: 판별한 묶음(1단계)·품목(2단계) 대 필요 근거(needed_gold_dev.csv, 124)에 든 품목 기준 행의 품목.
  기준 품목 = 필요 근거 단위에 연결된 품목 Category(v2 그래프의 (:Category {kind:'item'})-[:APPLIES_TO]->(:Unit)). 'a|b'는 둘 중 하나.
  분류: 맞음(기준 품목을 하나라도 고름) / 1단계 오류(기준 품목의 묶음을 고르지 않음) / 2단계 오류(묶음은 골랐는데 그 품목을 고르지 않음) / 품목 없음(최종 [] — 어느 단계에서 비었는지 함께).
  요점별 근거 초안(points_evidence_draft_dev.csv, 저자 확인 전)에만 있는 품목은 '[초안]'으로 따로 적는다.
개발 42 전용. 판별 결과는 gpt-4o-mini(AI)의 것이고, 원인 분류는 코드가 한 것이다.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]
RK = ROOT / "results" / "kg"
MISS_SCOPE = ["kca_0311-p1", "kca_0372-p1", "kca_0372-p2", "kca_0372-p4", "kca_0372-p5", "kca_0407-p2", "kca_0494-p1",
              "kca_0852-p1", "kca_0859-p6", "kca_0864-p1", "kca_0869-p1"]  # 후보 1회차 '라우팅 범위 밖' 11요점(docs/miss_causes_draft_1204.md)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", default="m3")
    ap.add_argument("--out", default="docs/item_route_diag_1205.md")
    ap.add_argument("--item-version", default="i3", choices=["i3", "i4"])
    ap.add_argument("--item-model", default="")
    a = ap.parse_args()
    os.environ["ITEM_VERSION"] = a.item_version
    os.environ["ITEM_MODEL"] = a.item_model
    os.environ["NEO4J_URI"] = "bolt://localhost:7688"
    import retrieve as R
    from build_graph import connect

    def no_call(_p):
        raise LookupError("캐시 없음")
    R._chat_json = no_call
    packs = json.loads((RK / f"packs_v2eval_{a.packs}.json").read_text(encoding="utf-8"))["packs"]
    qs = [json.loads(l) for l in (ROOT / "data" / "v2" / "questions_faq.jsonl").open(encoding="utf-8") if l.strip()]
    need = {r["qid"]: r for r in csv.DictReader((ROOT / "data" / "v2" / "needed_gold_dev.csv").open(encoding="utf-8-sig"))}
    draft: dict[str, dict[str, list[str]]] = {}
    for r in csv.DictReader((ROOT / "data" / "v2" / "points_evidence_draft_dev.csv").open(encoding="utf-8-sig")):
        draft.setdefault(r["qid"], {})[r["point_id"]] = r["근거 unit_id(AI 초안)"].split()
    fixed: dict[str, dict[str, list[str]]] = {}
    for r in csv.DictReader((ROOT / "data" / "v2" / "points_dev_fixed.csv").open(encoding="utf-8-sig")):
        fixed.setdefault(r["qid"], {})[r["point_id"]] = r["근거 unit_id"].split()
    d = d2 = connect()
    try:
        items = R.item_categories(d)
        recs, _, _ = d.execute_query("MATCH (c:Category {kind:'item'})-[:APPLIES_TO]->(u:Unit) RETURN u.unit_id AS u, collect(c.category_id) AS cs")
    finally:
        pass
    u2i = {r["u"]: sorted(r["cs"]) for r in recs}
    name = {i["id"]: i["name"] for i in items}
    grp_of = {i["id"]: i["grp"] for i in items}
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(it["grp"], []).append(it)
    gids = {f"G{n:02d}": g for n, g in enumerate(groups, 1)}
    gid_of = {g: n for n, g in gids.items()}
    clean = {g: re.sub(r"^\d+\.\s*|\(\d+개 (?:업종|품목|품종)\)", "", g).strip() for g in groups}
    sector = {it["grp"]: "[상품]" if int(it["id"].split("-")[1]) <= 5 else "[서비스업]" for it in items}

    def stages(text: str):
        """route_items와 같은 프롬프트·키로 캐시만 읽는다 → (1단계 묶음 ID들, 2단계 품목들) 또는 None."""
        try:
            g1, it2, _ = R.item_route_stages(d2, text)
        except LookupError:
            return None
        return g1, (it2 if g1 else [])

    def lab(i: str) -> str:
        return f"{i} {name.get(i, '?')[:22]}"

    def items_of(tokens: list[str]) -> list[set[str]]:
        """필요 근거 토큰마다(a|b는 합집합) 연결된 품목 집합. 품목 기준 행이 아닌 토큰은 건너뛴다."""
        out = []
        for t in tokens:
            s = {i for u in t.split("|") for i in u2i.get(u, [])}
            if s:
                out.append(s)
        return out

    rows, cls = [], Counter()
    info: dict[str, dict] = {}
    for q in qs:
        i = q["id"]
        p = packs[i]
        text = f"{q.get('background', '')}\n{q['question']}".strip()
        st = stages(text)
        g1, it2 = st if st else (None, None)
        used = p.get("items") if "dispute_standard" in p["route"] else p.get("items_parallel")
        gold_sets = items_of(need[i]["필요 근거"].split())
        gold = sorted(set().union(*gold_sets)) if gold_sets else []
        gold_rows = [t for t in need[i]["필요 근거"].split() if any(u in u2i for u in t.split("|"))]
        dr_units = sorted({u for us in draft.get(i, {}).values() for u in us if u in u2i})
        dr_items = sorted({x for u in dr_units for x in u2i[u]} - set(gold))
        pack = set(p["fill61"])
        in_pack = [t for t in gold_rows if any(u in pack for u in t.split("|"))]
        target = gold or dr_items
        if not target:
            c = "기준 품목 없음" + (f"(판별은 {len(used or [])}개 고름)" if used else "")
        elif set(used or []) & set(target):
            c = "맞음" if all(s & set(used) for s in gold_sets) or not gold else "맞음(기준 품목 일부)"
        elif not used:
            c = "품목 없음(1단계에서 묶음 없음)" if g1 == [] else "품목 없음(2단계에서 품목 없음)" if g1 else "품목 없음"
            if g1 and not {gid_of[grp_of[x]] for x in target if x in grp_of} & set(g1):
                c = "품목 없음(2단계에서 품목 없음 — 1단계 묶음도 다름)"
        elif g1 is not None and not {gid_of[grp_of[x]] for x in target if x in grp_of} & set(g1):
            c = "1단계 오류(묶음)"
        else:
            c = "2단계 오류(품목)"
        if target and not gold:
            c += " [초안 기준]"
        cls[re.sub(r"\(.*?\)| \[초안 기준\]", "", c) if target else "기준 품목 없음"] += 1
        info[i] = {"cls": c, "used": used or [], "gold": gold, "g1": g1, "pack": pack}
        rows.append(f"| {i} | {','.join(p['route'])} | {' '.join(g1) if g1 else ('없음' if g1 == [] else '캐시 없음')} | "
                    f"{'<br>'.join(lab(x) for x in (used or [])) or '없음'} | {'<br>'.join(lab(x) for x in gold) or '–'}"
                    f"{('<br>[초안] ' + ', '.join(lab(x) for x in dr_items)) if dr_items else ''} | "
                    f"{len(in_pack)}/{len(gold_rows)} | {len(p.get('item_slot', []))} | {c} |")
        if st and it2 is not None and sorted(it2) != sorted(used or []):
            rows[-1] += f" ← 캐시 재현 {it2}와 묶음 기록이 다름"

    out = [f"# 업종(품목) 판별 진단 — 개발 42 (12-04, 품목 판별 판 {a.item_version}, 모델 {a.item_model or 'gpt-4o-mini'}, 묶음 {a.packs})", "",
           f"묶음 `packs_v2eval_{a.packs}.json`의 판별 기록과 라우팅 캐시(1단계 묶음)를 읽었다. **새 호출·생성·채점 없음.** 판별은 gpt-4o-mini(AI), 분류는 코드.",
           "기준 품목 = 필요 근거(124)에 든 품목 기준 행(별표 Ⅱ 복원 행 `stdr-item-…`·공공데이터 `std-…`)에 연결된 품목. '[초안]'은 요점별 근거 초안(저자 확인 전)에만 있는 품목.",
           "'묶음 안 기준 행' = 필요 근거의 품목 기준 행 가운데 묶음(fill61 + 업종 자리)에 든 수.", "",
           "묶음 ID: " + " · ".join(f"{n} {clean[g]}" for n, g in gids.items()), "",
           "## 1. 분류 요약", "", "| 분류 | 문항 수 |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in cls.most_common()]
    out += ["", "## 2. 문항별", "", "| 문항 | 라우팅 | 1단계 묶음 | 판별 품목 | 기준 품목(필요 근거) | 묶음 안 기준 행 | 업종 자리 | 분류 |", "|---|---|---|---|---|---|---|---|"] + rows
    out += ["", "## 3. 후보 1회차에서 '라우팅 범위 밖'으로 놓친 11요점", "",
            "| 요점 | 연결된 근거(고정본 또는 [초안]) | 근거의 품목 | 판별 품목 | 해당 |", "|---|---|---|---|---|"]
    for pid in MISS_SCOPE:
        i = pid.rsplit("-", 1)[0]
        ev = fixed[i].get(pid) or []
        tag = ""
        if not ev:
            ev, tag = draft.get(i, {}).get(pid, []), "[초안] "
        miss = [u for u in ev if u not in info[i]["pack"]]
        its = sorted({x for u in miss for x in u2i.get(u, [])})
        if not its:
            where = "품목 판별과 무관(법 조항이 거래 유형 라우팅 범위 밖)"
        elif set(its) & set(info[i]["used"]):
            where = "품목은 맞음 — 그 행이 묶음에 못 듦"
        else:
            where = info[i]["cls"]
        out.append(f"| {pid} | {tag}{' '.join(miss)} | {', '.join(lab(x) for x in its) or '–'} | {', '.join(lab(x) for x in info[i]['used']) or '없음'} | {where} |")
    d2.close()
    Path(ROOT / a.out).write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
