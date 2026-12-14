#!/usr/bin/env python3
"""절차 규칙표·기관 안내 표의 law_ids가 말뭉치에 실제로 있는지 확인 (11-23).   python analyze/check_rule_ids.py"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
units = {u["unit_id"]: (d, u) for d in corpus["documents"] for u in d.get("units", [])}
bad = 0
for name in ("procedure_rules.csv", "agency_guide.csv"):
    rows = list(csv.DictReader((ROOT / "data" / name).open(encoding="utf-8")))
    ids = [(r.get("category") or r.get("guide_type"), r.get("step", ""), u) for r in rows for u in (r.get("law_ids") or "").split()]
    miss = [x for x in ids if x[2] not in units]
    bad += len(miss)
    print(f"{name}: law_ids {len(ids)}개, 말뭉치에 없음 {len(miss)}" + "".join(f"\n  없음: {c} {s} {u}" for c, s, u in miss))
for uid in sys.argv[1:]:
    d, u = units.get(uid, (None, None))
    print(f"\n[{uid}] " + (f"{d.get('law', '')} {d.get('article', '')} {d.get('title', '')}\n  {u['text'][:200]}" if u else "말뭉치에 없음"))
sys.exit(1 if bad else 0)
