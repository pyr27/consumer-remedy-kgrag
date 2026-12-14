#!/usr/bin/env python3
"""품목 Category 초안: 소비자분쟁해결기준 고시 별표 Ⅱ(stdg-b2)의 품목별 표 → data/item_categories.csv (저자 검토용).

원칙: 고시 본문만 본다. 소비자원 FAQ(평가 문항)는 읽지 않는다(평가 누수 방지).
    - 품목 = 별표 Ⅱ의 표 하나(label의 마지막 마디를 정규화). 제목만 있는 행·띄어쓰기 변형은 다음 표와 합친다.
    - aliases_gosi = 별표 Ⅰ(대상품목)의 '해당 품목' 칸(고시가 직접 든 예시 물품).
    - std_docs = 같은 기준이 공공데이터(std-*)로도 있는 품종. 두 출처에 같은 기준이 중복되어 있어 한 Category로 묶는다.
      초안은 이름으로 맞추지만, 공공데이터 품종명이 내용과 다른 경우가 있다(저자 검토 10-29: 전기통신기자재→전구,
      이민대행서비스→고시원운영업, 창호공사업→실내건축공사업). 검토된 행은 재실행해도 보존된다.
    - aliases_llm = (--aliases) 품목명과 고시 별칭만 주고 LLM이 만든 일상 표현. FAQ는 주지 않는다.
재실행하면 사람이 고친 행(reviewer != claude(AI))은 보존한다.

    python kg/build_item_categories.py              # 초안 생성(별칭 LLM 없이)
    python kg/build_item_categories.py --aliases    # + LLM 일상 표현(gpt-4o-mini, 캐시)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "item_categories.csv"
ALIAS_CACHE = ROOT / "results" / "kg" / "alias_cache.jsonl"
FIELDS = ["item_id", "group", "name", "b2_labels", "n_units", "std_docs", "aliases_gosi", "aliases_llm",
          "basis", "reviewer", "approved"]
MARK = re.compile(r"^(?:[①-⑳]-\d|[①-⑳]|\?|\(\d+\)|\d+\.)\s*")
PAREN_DROP = re.compile(r"\((?:\d+개 (?:업종|품목|품종)|\d[－\-.]+\d|\d+\.-\d|\d{4}\.\d+\.\d+\. 신설)\)")
# 공공데이터 std 품종 → 별표 Ⅰ 품종/업종 이름이 다른 경우 (AI 대응, 저자 검토 필요)
STD_NAME = {"가전제품": "전자제품", "모터싸이클": "모터사이클", "결혼정보업": "결혼중개업",
            "결혼준비대행업": "결혼준비대행업", "창호공사업": "건축자재(창호재)", "골프장": "골프장"}


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s).replace("ㆍ", "·")


def item_key(label: str) -> tuple[str, str]:
    parts = label.split(" > ")
    group = parts[1] if len(parts) > 1 else ""
    last = parts[2] if len(parts) > 2 else ""
    name = PAREN_DROP.sub("", MARK.sub("", last.strip())).strip()
    return group, ",".join(MARK.sub("", m) for m in norm(name).split(","))


def load_docs() -> dict[str, dict]:
    c = json.loads((DATA / "legal_corpus.json").read_text(encoding="utf-8"))
    return {d["doc_id"]: d for d in c["documents"]}


def annex1(docs) -> dict[str, str]:
    """별표 Ⅰ 표 → {정규화한 품종·업종 이름: 해당 품목}."""
    txt = "\n".join(u["text"] for u in docs["stdg-b1"]["units"])
    out, cur = {}, None
    for line in txt.split("\n"):
        if not line.startswith("┃") or "━" in line or re.search("─{3}", line):
            cur = None if re.search("─{3}", line) else cur
            continue
        cells = [x.strip() for x in re.split(r"[│┃]", line.strip("┃"))]
        if len(cells) < 4:
            continue
        kind, items = cells[2], " ".join(cells[3:]).strip()
        if kind and (cur is None or kind != cur):
            cur = norm(MARK.sub("", kind))
            out[cur] = items
        elif cur:
            out[cur] = (out[cur] + " " + items).strip()
    return {k: re.sub(r"\s+", " ", v).strip(" ,") for k, v in out.items() if k and k not in ("품종", "업종")}


def draft(docs) -> list[dict]:
    units = docs["stdg-b2"]["units"]
    tables: list[dict] = []
    for u in units:
        group, name = item_key(u.get("label", ""))
        if not name:
            continue
        t = tables[-1] if tables else None
        if t and t["group"] == group and (t["key"] == name or t["header_only"] or (t["n"] == 1 and name.startswith(t["key"][:3]))):
            if (t["header_only"] or t["n"] == 1) and t["key"] != name:
                t["key"], t["header_only"] = name, False
            t["labels"].append(u["label"].split(" > ")[-1])
            t["n"] += 1
            if t["n"] > 1:
                t["header_only"] = False
            continue
        tables.append({"group": group, "key": name, "labels": [u["label"].split(" > ")[-1]], "n": 1,
                       "header_only": bool(re.search(r"\(\d+개 업종\)", u["label"]))})
    # 같은 묶음 안에서 이름이 같은 표(띄어쓰기 변형으로 떨어진 것) 합치기
    merged: dict[tuple, dict] = {}
    for t in tables:
        k = (t["group"], t["key"])
        if k in merged:
            merged[k]["labels"] += t["labels"]
            merged[k]["n"] += t["n"]
        else:
            merged[k] = t
    a1 = annex1(docs)
    stds = {d["title"]: i for i, d in docs.items() if i.startswith("std-") and not d.get("handmade")}
    rows = []
    gidx: dict[str, int] = {}
    for (group, key), t in merged.items():
        g = gidx.setdefault(group, len(gidx) + 1)
        members = [norm(MARK.sub("", m)) for m in re.split(r"[,，]", key) if m] or [key]
        members = [re.sub(r"\(.*$", "", m) if m not in a1 else m for m in members] + members
        base = re.sub(r"\(.*\)$", "", key)
        if base == "건축자재":
            members.append("건축자재")
        gosi = [f"{m}: {a1[m]}" for m in dict.fromkeys(members) if a1.get(m)]
        std = [sid for title, sid in stds.items() if norm(STD_NAME.get(title, title)) in members + [key]]
        rows.append({"item_id": f"item-{g:02d}-{sum(r['group'] == group for r in rows) + 1:02d}", "group": group,
                     "name": key, "b2_labels": " | ".join(dict.fromkeys(t["labels"])), "n_units": t["n"],
                     "std_docs": "|".join(sorted(std)), "aliases_gosi": " / ".join(gosi), "aliases_llm": "",
                     "basis": "별표 Ⅱ 표 label + 별표 Ⅰ 해당 품목", "reviewer": "claude(AI)", "approved": "y"})
    return rows


def llm_aliases(rows: list[dict]) -> None:
    from openai import OpenAI
    client, model = OpenAI(), os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    cache = {}
    if ALIAS_CACHE.exists():
        for line in ALIAS_CACHE.open(encoding="utf-8"):
            try:
                e = json.loads(line)
                cache[e["key"]] = e["value"]
            except (json.JSONDecodeError, KeyError):
                pass
    ALIAS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    for r in rows:
        prompt = (f"소비자분쟁해결기준 고시의 품목 '{r['name']}'(업종 묶음: {r['group']})이 있습니다.\n"
                  f"고시가 든 해당 품목: {r['aliases_gosi'] or '(없음)'}\n"
                  "소비자가 상담 질문에서 이 품목을 가리킬 때 실제로 쓰는 일상 표현(물품명·서비스명·브랜드가 아닌 일반명사)을 "
                  "최대 15개, 쉼표로만 구분해 답하세요. 고시에 이미 있는 말은 빼고, 다른 품목과 헷갈리는 말은 넣지 마세요.")
        key = hashlib.sha1(f"{model}|{prompt}".encode()).hexdigest()
        if key not in cache:
            resp = client.chat.completions.create(model=model, temperature=0, messages=[{"role": "user", "content": prompt}])
            cache[key] = resp.choices[0].message.content.strip()
            with ALIAS_CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": cache[key]}, ensure_ascii=False) + "\n")
        r["aliases_llm"] = ", ".join(a.strip() for a in cache[key].replace("\n", ",").split(",") if a.strip())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aliases", action="store_true", help="LLM 일상 표현 열 채우기")
    args = ap.parse_args()
    rows = draft(load_docs())
    if args.aliases:
        llm_aliases(rows)
    kept, old = {}, {}
    if OUT.exists():
        old = {r["item_id"]: r for r in csv.DictReader(OUT.open(encoding="utf-8-sig"))}
        kept = {k: r for k, r in old.items() if r["reviewer"] != "claude(AI)"}
    rows = [kept.get(r["item_id"], r) for r in rows]
    # --aliases 없이 재실행해도 기존 LLM 별칭(열 단위)은 지우지 않는다. 별칭은 품목 라우팅 프롬프트에 들어가
    # 검색 결과에 영향을 주고, 캐시가 없으면 다시 만들 때 값이 달라진다 (코드 리뷰 M5, 11-12).
    restored = 0
    for r in rows:
        if not r["aliases_llm"] and old.get(r["item_id"], {}).get("aliases_llm"):
            r["aliases_llm"] = old[r["item_id"]]["aliases_llm"]
            restored += 1
    if restored:
        print(f"기존 aliases_llm 보존 {restored}행 (--aliases 없이 실행)")
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"품목 {len(rows)}개 (업종 묶음 {len({r['group'] for r in rows})}개), std 대응 {sum(bool(r['std_docs']) for r in rows)}개, "
          f"고시 별칭 있음 {sum(bool(r['aliases_gosi']) for r in rows)}개, 사람 검토 보존 {len(kept)}개 → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
