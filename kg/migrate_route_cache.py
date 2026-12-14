#!/usr/bin/env python3
"""라우팅 캐시(results/kg/route_cache.jsonl)의 옛 analyze 키 → 새 키 (11-12).

11-12부터 analyze() 캐시 키에 프롬프트 원문과 거래 유형 선택지의 해시가 들어간다(retrieve.analyze_key).
옛 키(analyze-{버전}|{모델}|{질문})로 저장된 결과를 새 키로도 쓸 수 있게, 문항 파일의 질문으로 옛 키를 계산해
있으면 새 키 항목을 덧붙인다. 라우팅을 다시 부르지 않으므로 보고 수치(v2 라우팅 결과)가 그대로 재현된다.
질문 텍스트를 알 수 없는 항목(CLI로 물어본 질문 등)은 옮기지 못하며, 그 질문은 다음에 LLM을 한 번 더 부른다.

    python kg/migrate_route_cache.py            # data/v2/questions_*.jsonl 전체 문항
    python kg/migrate_route_cache.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrieve as rt  # noqa: E402
from build_graph import DATA, connect  # noqa: E402


def question_texts() -> dict[str, str]:
    out = {}
    for p in sorted((DATA / "v2").glob("questions_*.jsonl")):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                q = json.loads(line)
                out[q["id"]] = f"{q.get('background', '')}\n{q['question']}".strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--versions", default="v2,v3")
    args = ap.parse_args()
    d = connect()
    try:
        cats = rt.routing_categories(d)
    finally:
        d.close()
    cache = rt._load_route_cache()
    texts = question_texts()
    added, present, missing = [], 0, 0
    for ver in args.versions.split(","):
        for qid, text in texts.items():
            old_key, new_key = rt.legacy_analyze_key(text, ver, rt.CHAT_MODEL), rt.analyze_key(text, cats, ver, rt.CHAT_MODEL)
            if old_key not in cache:
                missing += 1
                continue
            if new_key in cache:
                present += 1
                continue
            added.append({"key": new_key, "value": cache[old_key], "migrated_from": old_key, "version": ver})
    print(f"문항 {len(texts)} × 버전 {args.versions}: 옛 키 있음 → 새 키 추가 {len(added)}, 이미 있음 {present}, 옛 키 없음 {missing}")
    print(f"프롬프트 해시: " + ", ".join(f"{v}={rt.analyze_prompt_hash(cats, v)}" for v in args.versions.split(",")))
    if added and not args.dry_run:
        with rt.ROUTE_CACHE.open("a", encoding="utf-8") as f:
            for rec in added:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"덧붙임: {rt.ROUTE_CACHE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
