"""검증 루프 회귀 테스트 (가짜 Sonnet·mini, 그래프 없음).   python -m pytest -q pipeline"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.graph import build  # noqa: E402
from pipeline.nodes import Deps, decide, layer_of, parse_tail, verify_code  # noqa: E402

PACK = [{"unit_id": "ecom-17-1", "role": "진입", "text": "7일 이내 청약철회"},
        {"unit_id": "ecom-17-2", "role": "진입", "text": "철회 제한 사유"},
        {"unit_id": "ecom-17-2-proviso", "role": "예외", "text": "다만 표시한 경우"},
        {"unit_id": "door-4-1", "role": "적용 순서", "text": "다른 법률과의 관계"},
        {"unit_id": "stdg-b2-10", "role": "진입", "text": "기준표 행"}]
VALID = {p["unit_id"] for p in PACK} | {"ecom-99"}


def tail(kind="확정", claim="철회할 수 있다", keys="[ecom-17-1]", reason="없음"):
    return f"\n---\n결론 유형: {kind}\n핵심 판단: {claim}\n핵심 근거: {keys}\n조건부 사유 / 보류 사유: {reason}"


def make(answers, verdicts, exc=None, max_sonnet=2):
    """answers: Sonnet이 차례로 낼 답변, verdicts: mini가 차례로 낼 판정."""
    a, v, seen = list(answers), list(verdicts), {"sonnet_users": []}

    def sonnet(system, user):
        seen["sonnet_users"].append(user)
        return a.pop(0), (100, 10)

    deps = Deps(sonnet=sonnet, mini_json=lambda p: v.pop(0) if v else {"support": "supported"},
                get_pack=lambda s: (PACK, "ctx"), valid_ids=VALID,
                exceptions_of=lambda keys: exc or {}, max_sonnet=max_sonnet, system="SYS")
    return build(deps), seen


def run(app):
    return app.invoke({"qid": "t", "question": "반품되나요?", "background": ""})


# ---- 순수 함수 ----
def test_parse_tail_reads_fields_and_strips_block():
    body, t = parse_tail("본문입니다 [ecom-17-1]." + tail("조건부", reason="고지 여부에 따라 다름"))
    assert body == "본문입니다 [ecom-17-1]."
    assert t["ok"] and t["type"] == "조건부" and t["key_ids"] == ["ecom-17-1"] and "고지" in t["reason"]


def test_parse_tail_bold_markdown_and_missing():
    body, t = parse_tail("본문\n\n---\n**결론 유형:** 확정\n**핵심 판단:** 가능\n**핵심 근거:** [ecom-17-1] [ecom-17-2]\n**조건부 사유 / 보류 사유:** 없음")
    assert t["type"] == "확정" and t["key_ids"] == ["ecom-17-1", "ecom-17-2"] and t["claim"] == "가능"
    _, t2 = parse_tail("꼬리 블록 없는 답변 [ecom-17-1]")
    assert not t2["ok"]


def test_layer_labels_three_kinds():
    assert layer_of("ecom-17-1") == layer_of("term-6-1") == layer_of("cons-16") == "법률"
    assert layer_of("enf-21-1") == layer_of("consenf-b1-3") == "시행령"
    assert layer_of("stdg-b2-10") == layer_of("std-1011000-1") == layer_of("contfee-b0-2") == layer_of("ecomg-g10-1") == "고시·권고 기준"


def test_verify_code_outside_pack_and_invalid():
    _, t = parse_tail("근거 [ecom-99] [foo-1]" + tail())
    c = verify_code("근거 [ecom-99] [foo-1]", t, PACK, VALID, {})
    assert not c["code1"] and c["outside"] == ["ecom-99"] and c["invalid"] == ["foo-1"]


def test_verify_code_confirmed_without_key_ids_fails_code2():
    _, t = parse_tail("본문" + tail(keys=""))
    assert not verify_code("본문", t, PACK, VALID, {})["code2"]
    _, t = parse_tail("본문" + tail(kind="조건부", keys=""))
    assert verify_code("본문", t, PACK, VALID, {})["code2"]


def test_verify_code_exception_unreviewed_and_mentioned():
    exc = {"ecom-17-2": {"ecom-17-2-proviso"}}
    _, t = parse_tail("철회 불가 [ecom-17-2]" + tail(keys="[ecom-17-2]"))
    assert verify_code("철회 불가 [ecom-17-2]", t, PACK, VALID, exc)["exc_unreviewed"] == ["ecom-17-2-proviso"]
    assert verify_code("철회 불가 [ecom-17-2]. 다만 표시가 없으면 가능", t, PACK, VALID, exc)["code3"]
    assert verify_code("[ecom-17-2] [ecom-17-2-proviso]", t, PACK, VALID, exc)["code3"]


def test_verify_code_conflict_rule_only_when_two_families():
    _, t = parse_tail("x" + tail(keys="[ecom-17-1] [door-4-1]"))
    assert verify_code("x [ecom-17-1]", t, PACK, VALID, {})["code3"]  # door-4-1 자체를 인용함
    _, t = parse_tail("x" + tail(keys="[ecom-17-1]"))
    assert verify_code("x", t, PACK, VALID, {})["exc_needed"] == []


def test_decide_hold_answer_never_regenerates():
    _, t = parse_tail("자료 없음" + tail(kind="보류", keys="", claim=""))
    c = verify_code("자료 없음", t, PACK, VALID, {})
    assert decide(c, None, t) == []


# ---- 그래프 ----
def test_pass_through_keeps_first_answer():
    app, seen = make(["가능 [ecom-17-1]" + tail()], [{"support": "supported"}])
    s = run(app)
    assert len(seen["sonnet_users"]) == 1 and s["final_action"] == "none"
    assert s["final_answer"] == s["first_answer"] and "[법률] [ecom-17-1]" in s["final_answer"] and "결론 유형" not in s["final_answer"]


def test_partial_becomes_conditional_without_regen():
    app, seen = make(["가능 [ecom-17-1]" + tail()], [{"support": "partial", "missing_terms": ["환급 기한"]}])
    s = run(app)
    assert len(seen["sonnet_users"]) == 1 and s["final_type"] == "조건부" and s["final_action"] == "partial_to_conditional"
    assert s["final_answer"].startswith("※ 검증 결과") and "환급 기한" in s["final_answer"]


def test_unsupported_regenerates_once_then_ok():
    app, seen = make(["가능 [ecom-17-1]" + tail(), "조건부로 [ecom-17-2]" + tail("조건부", keys="[ecom-17-2]")],
                     [{"support": "unsupported", "reason": "다른 주제"}, {"support": "supported"}])
    s = run(app)
    assert len(seen["sonnet_users"]) == 2 and s["regen_reasons"] == ["unsupported"] and s["final_action"] == "regen_ok"
    assert "확인되지 않은 판단을 빼고" in seen["sonnet_users"][1] and "[직전 답변]" in seen["sonnet_users"][1]
    assert s["final_type"] == "조건부" and s["final_answer"] != s["first_answer"]


def test_regen_still_unsupported_becomes_hold_and_max_two_sonnet():
    app, seen = make(["가능 [ecom-99]" + tail(keys="[ecom-99]"), "가능 [ecom-99]" + tail(keys="[ecom-99]")], [])
    s = run(app)
    assert len(seen["sonnet_users"]) == 2 and s["final_action"] == "regen_to_hold" and s["final_type"] == "보류"
    assert s["final_answer"].startswith("제공된 자료만으로는") and sum(c["model"].startswith("claude") for c in s["calls"]) == 2


def test_exception_and_unsupported_merge_into_one_regen():
    exc = {"ecom-17-2": {"ecom-17-2-proviso"}}
    app, seen = make(["불가 [ecom-17-2]" + tail(keys="[ecom-17-2]"),
                      "다만 [ecom-17-2-proviso] 표시가 없으면 가능 [ecom-17-2]" + tail(keys="[ecom-17-2]")],
                     [{"support": "unsupported"}, {"support": "supported"}], exc=exc)
    s = run(app)
    assert s["regen_reasons"] == ["unsupported", "exception"] and len(seen["sonnet_users"]) == 2
    assert "예외·적용 순서" in seen["sonnet_users"][1] and "확인되지 않은 판단" in seen["sonnet_users"][1]
    assert s["final_action"] == "regen_ok"


def test_exception_only_regen_failure_keeps_regen_answer():
    exc = {"ecom-17-2": {"ecom-17-2-proviso"}}
    app, seen = make(["불가 [ecom-17-2]" + tail(keys="[ecom-17-2]"), "여전히 불가 [ecom-17-2]" + tail(keys="[ecom-17-2]")],
                     [{"support": "supported"}, {"support": "supported"}], exc=exc)
    s = run(app)
    assert s["regen_reasons"] == ["exception"] and s["final_action"] == "regen_ok" and len(seen["sonnet_users"]) == 2


def test_missing_tail_triggers_code2_regen():
    app, seen = make(["꼬리 없음 [ecom-17-1]", "가능 [ecom-17-1]" + tail()], [{"support": "supported"}])
    s = run(app)
    assert s["regen_reasons"] == ["code2"] and s["final_action"] == "regen_ok"


def test_hold_first_answer_not_regenerated():
    app, seen = make(["자료로 확인할 수 없습니다." + tail("보류", claim="", keys="", reason="자료 없음")], [])
    s = run(app)
    assert len(seen["sonnet_users"]) == 1 and s["final_type"] == "보류" and s["llm_checks"] == [None]


def test_regen_counts_generator_calls_when_generator_is_mini():
    """생성기와 검증기가 같은 모델(gpt-4o-mini)이어도 재생성 1회가 일어나야 한다."""
    a = ["가능 [ecom-17-1]" + tail(), "조건부 [ecom-17-1]" + tail("조건부")]
    v = [{"support": "unsupported"}, {"support": "supported"}]
    deps = Deps(sonnet=lambda s, u: (a.pop(0), (1, 1)), mini_json=lambda p: v.pop(0),
                get_pack=lambda s: (PACK, "ctx"), valid_ids=VALID, exceptions_of=lambda k: {},
                sonnet_model="gpt-4o-mini", mini_model="gpt-4o-mini")
    s = build(deps).invoke({"question": "반품되나요?"})
    assert s["final_action"] == "regen_ok" and sum(c["kind"] != "verify" for c in s["calls"]) == 2


def test_scope_gate_only_when_enabled():
    from pipeline.nodes import Deps as D
    deps = D(sonnet=lambda s, u: ("x" + tail(), (1, 1)), mini_json=lambda p: {"support": "supported"},
             get_pack=lambda s: (PACK, "ctx"), valid_ids=VALID, exceptions_of=lambda k: {}, scope=lambda q: "out_of_scope")
    assert build(deps, gate_scope=True).invoke({"question": "의료사고"})["final_action"] == "guide"
    s = build(deps, gate_scope=False).invoke({"question": "의료사고"})
    assert s["scope"] == "out_of_scope" and s["final_action"] == "none"


def test_scope_override_only_with_transaction_or_item():
    from pipeline.scope import decide_scope
    assert decide_scope("guide_only", ["ecommerce"], []) == ("in_scope", True)
    assert decide_scope("out_of_scope", ["dispute_standard"], ["item-10-03"]) == ("in_scope", True)
    assert decide_scope("guide_only", ["dispute_standard"], []) == ("guide_only", False)
    assert decide_scope("out_of_scope", [], []) == ("out_of_scope", False)
    assert decide_scope("in_scope", [], []) == ("in_scope", False)


# ---- 절차 규칙표·기관 안내 ----
def test_procedure_rules_cite_only_corpus_ids():
    import json
    from pipeline.procedure import load_agencies, load_rules
    root = Path(__file__).resolve().parent.parent
    corpus = json.loads((root / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    ids = {u["unit_id"] for d in corpus["documents"] for u in d.get("units", [])}
    missing = [u for r in load_rules() for u in r["law_ids"] if u not in ids]
    assert missing == []
    assert {r["step"] for r in load_rules() if r["category"] == "all"} == {2, 3}
    assert {"medical", "insurance", "traffic", "lease", "other"} <= set(load_agencies())


def test_procedure_steps_by_type_and_hold():
    from pipeline.procedure import procedure_steps, procedure_text
    s = procedure_steps(["continuous", "door_sales"], "조건부")
    assert [(r["category"], r["step"]) for r in s] == [("continuous", 1), ("door_sales", 1), ("all", 2), ("all", 3)]  # 라우터 순서
    assert procedure_steps(["dispute_standard", "ecommerce"], "조건부")[0]["category"] == "dispute_standard"
    assert [r["step"] for r in procedure_steps(["ecommerce"], "보류")] == [2, 3]
    assert procedure_steps([], "확정")[0]["category"] == "default"
    assert "[ecom-17-4]" in procedure_text(["ecommerce"], "확정")


def test_graph_attaches_procedure_and_guide_by_type():
    deps = Deps(sonnet=lambda s, u: ("가능 [ecom-17-1]" + tail(), (1, 1)), mini_json=lambda p: {"support": "supported"},
                get_pack=lambda s: (PACK, "ctx"), valid_ids=VALID, exceptions_of=lambda k: {},
                route=lambda q: ["ecommerce"], scope=lambda q: "guide_only", guide_type=lambda q: "medical")
    s = build(deps).invoke({"question": "반품되나요?"})
    assert "판매자에게 직접 요구" in s["procedure"] and "1372" in s["procedure"]
    g = build(deps, gate_scope=True).invoke({"question": "성형 부작용"})
    assert g["final_action"] == "guide" and "1670-2545" in g["final_answer"] and "공식 누리집" in g["final_answer"]
