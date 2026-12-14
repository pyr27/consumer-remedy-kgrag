"""라우터 v3 후처리 회귀 테스트 (LLM·DB 불필요).  python -m pytest kg -q

v3(11-08): scope(범위 판별)와 item_standard(품목 기준 축)를 거래 유형과 분리. dispute_standard는 두 자리 상한과
별도로 categories에 덧붙여진다. v2 후처리는 그대로여야 한다(보고된 v6 수치 재현용).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrieve  # noqa: E402

IDS = {"ecommerce", "door_sales", "multilevel", "continuous", "installment", "prepaid", "dispute_standard"}


def test_v3_item_standard_is_extra_axis_not_competing_for_two_slots():
    got = {"scope": "in_scope", "categories": ["prepaid", "door_sales"], "item_standard": True,
           "keywords": ["하자", "환급"], "issue": "x"}
    out = retrieve.parse_analysis(got, IDS, "v3")
    assert out["categories"] == ["prepaid", "door_sales", "dispute_standard"]  # kca_0539형: 세 번째로 들어온다
    assert out["scope"] == "in_scope" and out["item_standard"] is True


def test_v3_ignores_dispute_standard_listed_as_transaction_category():
    got = {"scope": "in_scope", "categories": ["dispute_standard", "ecommerce"], "item_standard": False}
    out = retrieve.parse_analysis(got, IDS, "v3")
    assert out["categories"] == ["ecommerce"]


def test_v3_out_of_scope_clears_categories_and_item_flag():
    got = {"scope": "guide_only", "categories": ["ecommerce"], "item_standard": True}
    out = retrieve.parse_analysis(got, IDS, "v3")
    assert out == {"categories": [], "keywords": [], "issue": "", "scope": "guide_only", "item_standard": False}


def test_v3_unknown_scope_defaults_to_in_scope_and_caps_two():
    got = {"scope": "???", "categories": ["ecommerce", "continuous", "door_sales", "bogus"]}
    out = retrieve.parse_analysis(got, IDS, "v3")
    assert out["scope"] == "in_scope" and out["categories"] == ["ecommerce", "continuous"]


def test_v2_postprocessing_unchanged():
    got = {"categories": ["dispute_standard", "ecommerce", "continuous"], "keywords": list("abcdefghij"), "issue": 1}
    out = retrieve.parse_analysis(got, IDS, "v2")
    assert out == {"categories": ["dispute_standard", "ecommerce"], "keywords": list("abcdefgh"), "issue": "1"}


class FakeDriver:
    def execute_query(self, *_a, **_k):
        rows = [{"id": "ecommerce", "name": "통신판매", "kind": "transaction"},
                {"id": "dispute_standard", "name": "분쟁해결기준", "kind": "standard"},
                {"id": "standard_terms", "name": "약관", "kind": "cross"},
                {"id": "item-04-01", "name": "가전", "kind": "item"}]
        return rows, None, None


def test_analyze_v3_prompt_excludes_dispute_standard_from_options(monkeypatch, tmp_path):
    seen = {}

    def fake_chat(prompt):
        seen["prompt"] = prompt
        return {"scope": "in_scope", "categories": ["ecommerce"], "item_standard": True, "keywords": ["하자"], "issue": "i"}

    monkeypatch.setattr(retrieve, "_chat_json", fake_chat)
    monkeypatch.setattr(retrieve, "ROUTER_VERSION", "v3")
    monkeypatch.setattr(retrieve, "ROUTE_CACHE", tmp_path / "cache.jsonl")
    out = retrieve.analyze(FakeDriver(), "온라인으로 산 TV가 고장났어요", use_cache=False)
    assert "- ecommerce:" in seen["prompt"] and "dispute_standard:" not in seen["prompt"]
    assert "item_standard" in seen["prompt"]
    assert out["categories"] == ["ecommerce", "dispute_standard"]
    # 캐시에 scope·item_standard까지 저장되어 다음 호출은 LLM 없이 같은 결과
    monkeypatch.setattr(retrieve, "_chat_json", lambda p: (_ for _ in ()).throw(AssertionError("LLM 호출됨")))
    assert retrieve.analyze(FakeDriver(), "온라인으로 산 TV가 고장났어요") == out
