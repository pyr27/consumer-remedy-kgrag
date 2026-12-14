"""되묻기 뼈대 테스트 (가짜 모델, 그래프 없음, 시험용 카탈로그 — 실제 카탈로그 내용과 무관).   python -m pytest -q pipeline"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langgraph.types import Command  # noqa: E402

from pipeline import clarify as C  # noqa: E402
from pipeline.graph import build  # noqa: E402
from pipeline.nodes import Deps  # noqa: E402

ROWS = [
    {"id": "T01", "우선순위": "1", "사실 이름": "계약 방식", "질문 문장": "어떻게 계약하셨나요?", "선택지": "판매원이 찾아옴 | 인터넷에서 주문 | 매장 방문",
     "선택지가 뜻하는 법적 사실": "방문판매 [route=door_sales] | 통신판매 [route=ecommerce] | 특수거래 아님 [route=none]", "쓰는 거래 유형": "전체",
     "근거 조문 ID": "door-2-1", "저자 판정": "y"},
    {"id": "T02", "우선순위": "3", "사실 이름": "받은 뒤 지난 날", "질문 문장": "받은 지 며칠 됐나요?", "선택지": "7일 이내 | 7일 넘음",
     "선택지가 뜻하는 법적 사실": "철회 기간 안 | 철회 기간 지남", "쓰는 거래 유형": "ecommerce", "근거 조문 ID": "ecom-17-1", "저자 판정": "y"},
    {"id": "T03", "우선순위": "2", "사실 이름": "업종", "질문 문장": "어떤 서비스인가요?", "선택지": C.ITEMS_MARK,
     "선택지가 뜻하는 법적 사실": "", "쓰는 거래 유형": "전체", "근거 조문 ID": "", "저자 판정": "y"},
    {"id": "T04", "우선순위": "4", "사실 이름": "기간", "질문 문장": "한 달 이상인가요?", "선택지": "예 | 아니요",
     "선택지가 뜻하는 법적 사실": "계속거래 [route+=continuous] | 계속거래 아님 [route-=continuous]", "쓰는 거래 유형": "전체", "근거 조문 ID": "", "저자 판정": "y"},
    {"id": "T05", "우선순위": "5", "사실 이름": "검수 전 항목", "질문 문장": "쓰이면 안 되는 질문인가요?", "선택지": "예 | 아니요",
     "선택지가 뜻하는 법적 사실": "가 | 나", "쓰는 거래 유형": "전체", "근거 조문 ID": "", "저자 판정": ""},
]
Q = "온라인 쇼핑몰에서 가방을 샀는데 반품할 수 있나요?"


def catalog(tmp_path):
    p = tmp_path / "cat.csv"
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=C.COLS)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in C.COLS} for r in ROWS])
    return C.load_catalog(p)


def test_catalog_loads_only_approved_and_validates(tmp_path):
    cat = catalog(tmp_path)
    assert [c["id"] for c in cat] == ["T01", "T03", "T02", "T04"]  # 우선순위 순, 검수 전(T05) 제외
    assert C.validate(cat, {"door-2-1", "ecom-17-1"}, {"door_sales", "ecommerce", "continuous"}) == []
    assert any("말뭉치에 없는" in e for e in C.validate(cat, {"door-2-1"}, {"door_sales", "ecommerce", "continuous"}))
    assert C.load_catalog(tmp_path / "none.csv") == []


def test_filter_drops_stated_fabricated_unknown_and_caps(tmp_path):
    cat = catalog(tmp_path)
    got = {"items": [{"id": "T02", "needed": True, "stated": ""}, {"id": "T01", "needed": True, "stated": "온라인 쇼핑몰에서"},
                     {"id": "T04", "needed": True, "stated": "한 달 넘게 다녔다"}, {"id": "T99", "needed": True, "stated": ""},
                     {"id": "T03", "needed": False, "stated": ""}]}
    keep, dropped = C.filter_selection(got, cat, Q, ["ecommerce"])
    assert [c["id"] for c in keep] == ["T02"]
    why = {d["id"]: d["why"] for d in dropped}
    assert why["T01"] == "질문에 이미 있음" and why["T04"].startswith("지어낸 구절") and why["T99"] == "목록에 없는 id" and why["T03"] == "업종 질문은 코드가 띄움"
    assert "T03" not in C.select_prompt(cat, Q, ["ecommerce"])  # 업종 질문은 고르기 목록에 없다
    # 거래 유형이 맞지 않으면 버림, 상한 3개
    keep, dropped = C.filter_selection({"items": [{"id": "T02", "needed": True, "stated": ""}]}, cat, Q, ["door_sales"])
    assert keep == [] and dropped[0]["why"] == "이 거래 유형·품목에서 쓰지 않는 항목"
    allneed = {"items": [{"id": i, "needed": True, "stated": ""} for i in ("T04", "T02", "T03", "T01")]}
    keep, dropped = C.filter_selection(allneed, cat, Q, ["ecommerce"])
    assert [c["id"] for c in keep] == ["T01", "T02", "T04"]  # 업종 후보가 없으면 업종 질문은 들지 않는다
    keep, dropped = C.filter_selection(allneed, cat, Q, ["ecommerce"], item_entry=next(c for c in cat if c["kind"] == "items"))
    assert [c["id"] for c in keep] == ["T01", "T03", "T02"] and dropped[-1]["why"].startswith("상한")  # 코드가 띄운 업종 질문도 상한 3에 포함


def test_item_condition_limits_catalog(tmp_path):
    cat = catalog(tmp_path)
    cat[0] = {**cat[0], "item_prefix": ["item-04"]}
    assert cat[0] not in C.catalog_for(cat, ["ecommerce"]) and cat[0] not in C.catalog_for(cat, ["ecommerce"], ["item-15-03"])
    assert cat[0] in C.catalog_for(cat, ["ecommerce"], ["item-04-11"])


def test_real_catalog_is_well_formed():
    cat = C.load_catalog()
    if not cat:
        return
    import json
    root = Path(__file__).resolve().parent.parent
    valid = {u["unit_id"] for d in json.loads((root / "data" / "legal_corpus_v2.json").read_text(encoding="utf-8"))["documents"] for u in d.get("units", [])}
    cats = {r["category_id"] for r in csv.DictReader((root / "data" / "categories.csv").open(encoding="utf-8-sig"))}
    assert C.validate(cat, valid, cats) == []
    assert sum(c["kind"] == "items" for c in cat) == 1 and len(cat) <= 15


def test_questions_always_have_unknown_and_items_choices(tmp_path):
    cat = catalog(tmp_path)
    cand = [{"id": f"item-0{i}", "name": f"업종{i}"} for i in range(1, 7)]
    qs = C.build_questions(cat, cand)
    assert all(q["choices"][-1] == C.UNKNOWN for q in qs)
    items = next(q for q in qs if q["kind"] == "items")
    assert items["choices"] == ["업종1", "업종2", "업종3", "업종4", C.NONE_OF, C.UNKNOWN] and len(items["item_ids"]) == 4
    assert all(q["kind"] != "items" for q in C.build_questions(cat, cand[:1]))  # 후보가 하나뿐이면 업종 질문을 내지 않는다


def test_apply_answers_reroutes_and_keeps_unknown_as_condition(tmp_path):
    cat = catalog(tmp_path)
    qs = C.build_questions(cat, [{"id": "item-a", "name": "가업"}, {"id": "item-b", "name": "나업"}])
    r = C.apply_answers(qs, {"T01": "판매원이 찾아옴", "T03": "나업", "T02": C.UNKNOWN, "T04": "자유 서술"}, cat, ["ecommerce", "standard_terms"])
    assert r["cats"] == ["standard_terms", "door_sales"] and r["item"] == "item-b" and r["rerouted"]
    none = C.apply_answers(qs, {"T03": C.NONE_OF}, cat, ["ecommerce"])
    assert none["item"] is None and not none["rerouted"] and "- 업종: 제시된 후보에 해당 없음" in C.fact_block(none["confirmed"], [])
    assert [u["id"] for u in r["unknown"]] == ["T02", "T04"] and r["invalid"] == 1
    block = C.fact_block(r["confirmed"], r["unknown"])
    assert "[확인된 사실]\n- 계약 방식: 판매원이 찾아옴" in block and "[확인되지 않은 사실]\n- 받은 뒤 지난 날" in block
    same = C.apply_answers(qs[:1], {"T01": "인터넷에서 주문"}, cat, ["ecommerce"])
    assert not same["rerouted"] and C.fact_block([], []) == ""


# ---- 그래프: 중단 → 재개 ----
def make(tmp_path, select, verify=False):
    seen = {"users": [], "systems": [], "packs": []}

    def sonnet(system, user):
        seen["systems"].append(system)
        seen["users"].append(user)
        return "답변 [ecom-17-1].", (100, 10)

    def get_pack(s):
        seen["packs"].append((tuple(s.get("route_override") or []), s.get("clarify_item") or ""))
        return [{"unit_id": "ecom-17-1", "role": "진입", "text": "7일"}], "ctx-re" if s.get("route_override") else "ctx"

    deps = Deps(sonnet=sonnet, mini_json=lambda p: {"support": "supported"}, get_pack=get_pack, valid_ids={"ecom-17-1"},
                exceptions_of=lambda k: {}, route=lambda q: ["ecommerce"], system="SYS",
                extra={"clarify_select": select, "item_candidates": lambda q: []})
    return build(deps, clarify=True, verify=verify, catalog=catalog(tmp_path)), seen


def test_graph_without_questions_runs_straight_and_input_is_unchanged(tmp_path):
    app, seen = make(tmp_path, lambda q, cats, items=None: {"items": []})
    cfg = {"configurable": {"thread_id": "a"}}
    s = app.invoke({"qid": "t", "question": Q, "background": ""}, cfg)
    assert "__interrupt__" not in s and s["final_answer"] == "답변 [ecom-17-1]."
    assert seen["systems"] == ["SYS"] and "[확인" not in seen["users"][0] and seen["packs"] == [((), "")]
    assert {"route", "retrieve", "select", "generate"} <= set(s["timings"])


def test_graph_interrupts_then_resumes_with_reroute(tmp_path):
    app, seen = make(tmp_path, lambda q, cats, items=None: {"items": [{"id": "T01", "needed": True, "stated": ""}, {"id": "T02", "needed": True, "stated": ""}]})
    cfg = {"configurable": {"thread_id": "b"}}
    s = app.invoke({"qid": "t", "question": "가방을 샀는데 반품할 수 있나요?", "background": ""}, cfg)
    asked = s["__interrupt__"][0].value["questions"]
    assert [q["id"] for q in asked] == ["T01", "T02"] and seen["users"] == []  # 답변 생성 전에 멈춤
    s = app.invoke(Command(resume={"T01": "판매원이 찾아옴", "T02": C.UNKNOWN}), cfg)
    assert s["rerouted"] == {"before": ["ecommerce"], "after": ["door_sales"], "item": None} and s["context"] == "ctx-re"
    assert seen["packs"][-1] == (("door_sales",), "")
    assert "[확인된 사실]\n- 계약 방식: 판매원이 찾아옴" in seen["users"][0] and "[확인되지 않은 사실]\n- 받은 뒤 지난 날" in seen["users"][0]
    assert seen["systems"][0] == "SYS" + C.FACT_RULES


def test_graph_can_stop_before_apply_even_without_questions(tmp_path):
    """평가 스크립트는 질문이 0개인 문항을 생성 전에 멈춰 비교 조건의 답변을 복사한다."""
    app, seen = make(tmp_path, lambda q, cats, items=None: {"items": []})
    cfg = {"configurable": {"thread_id": "c"}}
    s = app.invoke({"qid": "t", "question": Q, "background": ""}, cfg, interrupt_before=["apply"])
    assert not s.get("__interrupt__") and seen["users"] == [] and app.get_state(cfg).values["clarify_questions"] == []


def test_responder_returns_only_listed_labels():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analyze"))
    import clarify_responder as RESP
    qs = [{"id": "T01", "question": "어떻게 계약하셨나요?", "choices": ["판매원이 찾아옴", "인터넷에서 주문", C.UNKNOWN]},
          {"id": "T02", "question": "받은 지 며칠 됐나요?", "choices": ["7일 이내", "7일 넘음", C.UNKNOWN]}]
    fake = lambda prompt: {"answers": [{"id": "T01", "label": "인터넷에서 주문", "already_stated": True, "basis": "온라인"},
                                       {"id": "T02", "label": "아마 5일쯤 된 것 같습니다"}]}
    answers, log = RESP.respond(Q, qs, "기준 답", "", chat=fake)
    assert answers == {"T01": "인터넷에서 주문", "T02": C.UNKNOWN}
    assert log[0]["already_stated"] and log[1]["format_error"] and log[1]["raw_label"].startswith("아마")
    assert RESP.respond(Q, [], "기준 답") == ({}, [])
    assert '"판매원이 찾아옴" / "인터넷에서 주문"' in RESP.build_prompt(Q, qs, "기준 답", "")


def test_item_question_is_raised_by_code_when_two_or_more_candidates(tmp_path):
    app, seen = make(tmp_path, lambda q, cats, items=None: {"items": []})
    cfg = {"configurable": {"thread_id": "d"}}
    s = app.invoke({"qid": "t", "question": Q, "background": ""}, cfg)
    assert "__interrupt__" not in s  # 후보 0개 → 묻지 않음


def test_top_type_groups_rows_by_first_dispute_level():
    from pipeline.clarify_retrieve import top_type
    assert top_type("a", "[예식업] 소비자의 귀책사유로 인한 계약해제 > 60일전까지 → 10% 배상") == "소비자의 귀책사유로 인한 계약해제"
    assert top_type("n1", "[예식업] 비고 — 총비용이란…") == "단위:n1" and top_type("s1", "기준 글") == "단위:s1"


def test_default_build_is_v1_graph():
    deps = Deps(sonnet=lambda s, u: ("x", (1, 1)), mini_json=lambda p: {}, get_pack=lambda s: ([], ""), valid_ids=set(), exceptions_of=lambda k: {})
    nodes = set(build(deps).get_graph().nodes)
    assert not nodes & {"route", "clarify_select", "ask", "apply"} and {"verify_code", "verify_llm", "plan"} <= nodes


def test_responder_is_not_in_service_path():
    root = Path(__file__).resolve().parent.parent
    for d in ("pipeline", "app"):
        for f in (root / d).glob("*.py"):
            if f.name != "test_clarify.py":
                assert "clarify_responder" not in f.read_text(encoding="utf-8"), f
