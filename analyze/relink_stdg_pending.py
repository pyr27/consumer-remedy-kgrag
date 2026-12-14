#!/usr/bin/env python3
"""'복원 후 재연결 대상' 24건(data/v2/needed_gold_stdg_pending_dev.csv)에 새 ID 후보를 붙인다. LLM 호출 없음.

    python analyze/relink_stdg_pending.py

후보 = data/stdg_restore_map.csv에서 old_ids에 그 옛 조각이 들어 있는 새 단위 전부(옛 조각 하나가 여러 행·비고에 걸친다).
순서 = '기준 답의 해당 문장'과 새 단위 본문의 글자 2-gram 겹침(기준 답 쪽 2-gram 가운데 새 단위에 있는 비율)이 큰 순 — 코드 계산이며 판정이 아니다.
'복원 후 새 unit_id' 칸은 비워 둔다(저자가 후보 가운데 골라 적는다). 상태가 기각·승인 취소인 행에도 후보는 붙인다(참고).
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "v2"
PATH = V2 / "needed_gold_stdg_pending_dev.csv"
NEW = ["새 ID 후보(겹침 큰 순)", "후보 수", "1순위 후보 본문", "1순위 겹침", "2순위 후보 본문", "2순위 겹침"]


def grams(t: str) -> set[str]:
    t = re.sub(r"[^가-힣0-9A-Za-z%]", "", t)
    return {t[i:i + 2] for i in range(len(t) - 1)}


def main() -> int:
    with (ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig") as f:
        m = list(csv.DictReader(f))
    corpus = json.loads((ROOT / "data" / "legal_corpus_v2.json").read_text(encoding="utf-8"))
    text = {u["unit_id"]: u["text"] for d in corpus["documents"] if d["doc_id"] == "stdg-b2" for u in d["units"]}
    by_old: dict[str, list[str]] = {}
    for r in m:
        for o in r["old_ids"].split():
            by_old.setdefault(o, []).append(r["new_id"])
    with PATH.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    fields = [c for c in rows[0] if c not in NEW]
    k = fields.index("복원 후 새 unit_id")
    fields = fields[:k] + NEW + fields[k:]
    for r in rows:
        ref = grams(r["기준 답의 해당 문장"])
        cands = by_old.get(r["옛 unit_id(표 조각)"], [])
        scored = sorted(((len(ref & grams(text[c])) / max(1, len(ref)), c) for c in cands), key=lambda x: -x[0])
        r[NEW[0]] = " ".join(c for _, c in scored)
        r[NEW[1]] = len(scored)
        for j, (a, b) in enumerate(((NEW[2], NEW[3]), (NEW[4], NEW[5]))):
            r[a] = f"{scored[j][1]}: {text[scored[j][1]]}" if len(scored) > j else ""
            r[b] = f"{scored[j][0]:.2f}" if len(scored) > j else ""
    with PATH.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)}행, 후보 없는 행 {sum(not r[NEW[0]] for r in rows)}, 후보 수 중앙값 {sorted(int(r[NEW[1]]) for r in rows)[len(rows) // 2]}")
    for r in rows:
        print(f"  {r['qid']} {r['옛 unit_id(표 조각)']} [{r['상태']}] → {r[NEW[0]].split()[:3]} (1순위 겹침 {r[NEW[3]]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
