#!/usr/bin/env python3
"""진단(11-30, 설정·말뭉치는 바꾸지 않음): 필요 근거 가운데 fill61 묶음에 빠진 unit의 원인 분류 + stdg-b2 표 조각 통계.

    python analyze/diagnose_needed.py

원인(위에서부터 먼저 해당하는 것):
  A 라우팅 범위 밖    : 그 문항의 라우팅 범위(scope_ids: 거래 유형 + 약관 + 고른 품목)에 unit이 없음. 품목표 행이면 '품목이 안 잡힘'.
  B 진입점 순위 밖    : 범위 안이지만 진입 순위(hybrid, 후보 400)에서 60위 밖(61~400위 또는 400위 밖).
     └ B-관계: 묶음(pack40) 안 단위와 그래프 관계가 있는데도 확장으로 들어오지 않음 → '관계 확장 규칙에 없음'(관계 종류 표시).
  C 묶음 예산에서 밀림: 진입 60위 안인데 조 선택(법령 4·고시 2)·형제 항 상한(4)·예산 40·채움 61에서 빠짐.
fill61 포함 여부는 11-17 실행에 저장된 묶음 기준, 순위·범위는 이 스크립트가 같은 설정으로 다시 계산(임베딩 미세 차이 가능).
"""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "kg"), str(ROOT / "analyze")]
from build_graph import connect  # noqa: E402
from needed_gold import load_packs, load_qs  # noqa: E402
from retrieve import analyze, embed_query, entry, route_items, scope_ids  # noqa: E402

REL_Q = """MATCH (u:Unit {unit_id: $u})-[r]-(p:Unit) WHERE p.unit_id IN $pack
RETURN type(r) AS t, startNode(r).unit_id = $u AS out, p.unit_id AS p LIMIT 10"""


def main() -> int:
    qs, packs = load_qs("dev"), load_packs("dev")
    app = json.loads((ROOT / "results" / "v2" / "needed_gold_dev_applied.json").read_text(encoding="utf-8"))
    d = connect()
    item_units = {r["id"] for r in d.execute_query("MATCH (c:Category {kind:'item'})-[:APPLIES_TO]->(u:Unit) RETURN DISTINCT u.unit_id AS id")[0]}
    rows = []
    try:
        for qid, need in app["need"].items():
            miss = [u for u in need if u not in packs[qid]["fill61"]]
            if not miss:
                continue
            q = qs[qid]
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            info = analyze(d, text)
            cats = info["categories"]
            items = route_items(d, text) if "dispute_standard" in cats else None
            scope = scope_ids(d, cats, items)
            ftq = " ".join(info["keywords"]) if info.get("keywords") else text
            vec = embed_query(f"{text}\n쟁점: {info.get('issue', '')}\n용어: {', '.join(info.get('keywords') or [])}") if info.get("keywords") else embed_query(text)
            rank = {u: n for n, (u, _) in enumerate(entry(d, ftq, scope, k=400, pool=400, vec=vec), 1)}
            for u in miss:
                kind = "명시" if u in q["contexts"] else "추가(승인)"
                if u not in scope:
                    cause, detail = "A 라우팅 범위 밖", ("품목표 행 — " + ("품목 기준으로 라우팅 안 됨" if "dispute_standard" not in cats else f"다른 품목이 잡힘 {items}")) if u in item_units else f"라우팅 {cats}"
                elif rank.get(u, 999) > 60:
                    rel = d.execute_query(REL_Q, {"u": u, "pack": list(packs[qid]["pack40"])})[0]
                    r = rank.get(u)
                    if rel:
                        cause = "B-관계 진입 순위 밖 + 관계 확장 규칙에 없음"
                        detail = f"순위 {r or '400 밖'}; " + ", ".join(sorted({f"{x['t']}{'→' if x['out'] else '←'}{x['p']}" for x in rel})[:3])
                    else:
                        cause, detail = "B 진입 순위 밖", f"순위 {r or '400 밖'}, 묶음 단위와 관계 없음"
                else:
                    cause, detail = "C 묶음 예산에서 밀림", f"순위 {rank[u]}"
                rows.append({"qid": qid, "unit_id": u, "구분": kind, "원인": cause, "상세": detail, "라우팅": " ".join(cats), "품목": " ".join(items or []),
                             "B1 flat 61": "Y" if u in packs[qid]["b1_61"] else "N", "범위 없는 flat 61": "Y" if u in packs[qid]["noroute61"] else "N"})
    finally:
        d.close()
    out = ROOT / "data" / "v2" / "needed_gold_missing_causes_dev.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"필요 근거 중 fill61에 빠진 unit {len(rows)}개 ({len({r['qid'] for r in rows})}문항): 명시 {sum(r['구분'] == '명시' for r in rows)}, 추가(승인) {sum(r['구분'] != '명시' for r in rows)}")
    for (c, k), n in sorted(Counter((r["원인"], r["구분"]) for r in rows).items()):
        print(f"  {c} / {k}: {n}")
    print("  그중 B1 flat 61에는 있음:", sum(r["B1 flat 61"] == "Y" for r in rows), "| 범위 없는 flat 61에는 있음:", sum(r["범위 없는 flat 61"] == "Y" for r in rows))
    for r in rows:
        print(f"  {r['qid']} {r['unit_id']:22} {r['구분']:7} {r['원인']} | {r['상세'][:90]}")

    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    U = {u["unit_id"]: u["text"] for doc in corpus["documents"] for u in doc.get("units", [])}
    b2 = {k: v for k, v in U.items() if k.startswith("stdg-b2-")}
    box = [k for k, v in b2.items() if any(ch in v for ch in "┃│┠┣━─")]
    L = [len(v) for v in b2.values()]
    cells = lambda v: sum(len(x.strip()) for x in v.replace("┃", "│").split("│") if x.strip() and not set(x.strip()) <= set("━─┏┓┗┛┠┨┣┫┯┷┿┼┬┴ "))
    print(f"\nstdg-b2 단위 {len(b2)}개, 표 괘선 문자가 든 단위 {len(box)}개({len(box) / len(b2):.0%}), 길이 평균 {statistics.mean(L):.0f}자·중앙값 {statistics.median(L):.0f}자, "
          f"괘선·공백을 뺀 실제 글자 평균 {statistics.mean(cells(v) for v in b2.values()):.0f}자")
    print(f"  한 단위의 줄 수 평균 {statistics.mean(v.count(chr(10)) + 1 for v in b2.values()):.1f}줄 (표의 가로줄 3~4줄씩 끊겨 저장됨)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
