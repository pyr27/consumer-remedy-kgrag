"""정답 칸 'a|b'(둘 중 하나면 충족) 읽기 테스트 — 12-04 최종 세트 정답 수정에 맞춤. 모델 호출 없음.

    python -m pytest -q analyze/test_gold_ids.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))

from gold_ids import alts, members, tok_hit  # noqa: E402
from grade_v3_code import code_check  # noqa: E402


def test_alts_members():
    assert alts("a") == ["a"]
    assert alts("a|b") == ["a", "b"]
    assert members(["x", "a|b", "a"]) == ["x", "a", "b"]
    assert members("x a|b") == ["x", "a", "b"]


def test_tok_hit():
    assert tok_hit("a|b", {"b"})
    assert tok_hit("a", {"a", "z"})
    assert not tok_hit("a|b", {"c"})


def _qrow(explicit: str) -> dict:
    return {"명시 근거": explicit, "필요 근거": explicit}


def test_code_check_or_token_counts_once():
    """'a|b' 칸은 하나만 인용해도 충족, 분모는 칸 수 그대로, 둘 다 인용해도 한 번만 센다."""
    q = _qrow("ecom-17-2 ecom-17-5 ecom-18-3|ecom-18-6")
    valid = {"ecom-17-2", "ecom-17-5", "ecom-18-3", "ecom-18-6", "ecom-18-7"}
    c = code_check("근거 [ecom-17-2] [ecom-17-5] [ecom-18-6]", [], q, None, valid)
    assert c["explicit"]["recall"] == "3/3" and c["explicit"]["all_cited"]
    assert c["explicit"]["precision"] == "3/3"
    c = code_check("[ecom-17-2] [ecom-17-5] [ecom-18-3] [ecom-18-6]", [], q, None, valid)
    assert c["explicit"]["recall"] == "3/3" and c["explicit"]["precision"] == "4/4"
    c = code_check("[ecom-17-2] [ecom-18-7]", [], q, None, valid)
    assert c["explicit"]["recall"] == "1/3" and not c["explicit"]["all_cited"]
    assert c["explicit"]["precision"] == "1/2"


def test_code_check_plain_unchanged():
    """'|'가 없는 정답은 전과 같은 결과."""
    q = _qrow("door-3-1 door-3-1-proviso")
    c = code_check("[door-3-1]", [], q, ["door-3-1"], {"door-3-1", "door-3-1-proviso"})
    assert c["explicit"]["hit"] == ["door-3-1"] and c["explicit"]["recall"] == "1/2"
    assert c["outside_pack"] == []


def test_final_set_tokens_exist_in_corpus():
    """최종 세트 정답의 모든 ID(대안 포함)가 v1 말뭉치에 있다."""
    units = {u["unit_id"] for d in json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))["documents"]
             for u in d.get("units", [])}
    qs = [json.loads(l) for l in (ROOT / "data" / "v2" / "questions_final.jsonl").open(encoding="utf-8") if l.strip()]
    assert not [u for q in qs for u in members(q["contexts"]) if u not in units]
    ors = {q["id"]: t for q in qs for t in q["contexts"] if "|" in t}
    assert ors == {"kca_0367": "std-1017000-3|std-1017000-4", "kca_0371": "std-1017000-7|std-1017000-9", "kca_0250": "ecom-18-3|ecom-18-6"}
