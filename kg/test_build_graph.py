"""코퍼스 → 노드·관계 변환 회귀 테스트 (DB 불필요).  python -m pytest kg -q

11-12: 항이 없는 조(정의 조 등)의 호가 '항'으로, 그 목이 '호'로 적재되고 SUB_OF가 빠지던 버그(코드 리뷰 H1)를 고정한다.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graph import build_rows, parent_of, unit_kind  # noqa: E402


def test_kind_follows_label_in_article_documents():
    assert unit_kind("ecom-17-1", "ecom-17", "ecom", "①") == "paragraph"
    assert unit_kind("ecom-17-1-1", "ecom-17", "ecom", "① 1.") == "item"
    assert unit_kind("ecom-19-1-1-1", "ecom-19", "ecom", "1. 가.") == "subitem"
    # 항 없는 조: 호는 호, 목은 목 (전에는 마디 수만 봐서 항·호로 잘못 분류)
    assert unit_kind("ecom-2-1", "ecom-2", "ecom", "1.") == "item"
    assert unit_kind("ecom-2-5-1", "ecom-2", "ecom", "5. 가.") == "subitem"
    assert unit_kind("term-14-1", "term-14", "term", "1.") == "item"


def test_kind_special_cases_unchanged():
    assert unit_kind("std-1014000-20", "std-1014000", "std", "") == "criterion"
    assert unit_kind("stdg-b2-165", "stdg-b2", "stdg", "Ⅱ. 서비스업 > …") == "annex"
    assert unit_kind("consenf-b1-4-1", "consenf-b1", "consenf", "제4호 가목") == "annex"
    assert unit_kind("ecom-17-2-5-proviso", "ecom-17", "ecom", "② 5. 단서") == "proviso"
    assert unit_kind("door-31", "door-31", "door", "") == "article"
    assert unit_kind("ecom-2-0", "ecom-2", "ecom", "본문") == "body"


def test_kind_falls_back_to_depth_without_label_or_for_outline_documents():
    assert unit_kind("ecom-17-1", "ecom-17", "ecom", "") == "paragraph"
    assert unit_kind("ecom-17-1-1", "ecom-17", "ecom", "") == "item"
    # 지침(ecomg-g10)은 조문 형식이 아니라 '가.'가 첫 단계 → 전처럼 마디 수로
    assert unit_kind("ecomg-g10-1", "ecomg-g10", "ecomg", "가.") == "paragraph"


def test_parent_of_links_items_of_paragraphless_article_to_body():
    ids = {"ecom-2-0", "ecom-2-1", "ecom-2-5", "ecom-2-5-1", "ecom-17-1", "ecom-17-1-1"}
    assert parent_of("ecom-2-1", "ecom-2", "item", ids) == "ecom-2-0"
    assert parent_of("ecom-2-5-1", "ecom-2", "subitem", ids) == "ecom-2-5"
    assert parent_of("ecom-17-1-1", "ecom-17", "item", ids) == "ecom-17-1"
    assert parent_of("ecom-17-1", "ecom-17", "paragraph", ids) is None
    assert parent_of("ecom-99-1", "ecom-99", "item", ids) is None  # 본문이 코퍼스에 없으면 잇지 않는다


def test_build_rows_sub_of_for_paragraphless_article():
    corpus = {"documents": [
        {"doc_id": "term-14", "law": "약관법", "article": "제14조", "title": "소송 제기의 금지 등", "units": [
            {"unit_id": "term-14-0", "label": "본문", "text": "다음 각 호의 조항은 무효로 한다."},
            {"unit_id": "term-14-1", "label": "1.", "text": "고객에게 불리한 조항"},
            {"unit_id": "term-14-2", "label": "2.", "text": "입증책임 전가 조항"},
            {"unit_id": "term-14-2-proviso", "label": "2. 단서", "text": "다만, …"},
        ]},
        {"doc_id": "ecom-17", "law": "전자상거래법", "article": "제17조", "title": "청약철회등", "units": [
            {"unit_id": "ecom-17-1", "label": "①", "text": "…"},
            {"unit_id": "ecom-17-1-1", "label": "① 1.", "text": "…"},
        ]},
        {"doc_id": "std-x", "law": "분쟁해결기준", "handmade": True,
         "units": [{"unit_id": "std-x-1", "label": "", "text": "제외"}]},
    ]}
    rows = build_rows(corpus)
    kinds = {u["unit_id"]: u["kind"] for u in rows["units"]}
    assert kinds == {"term-14-0": "body", "term-14-1": "item", "term-14-2": "item", "term-14-2-proviso": "proviso",
                     "ecom-17-1": "paragraph", "ecom-17-1-1": "item"}
    assert sorted((r["child"], r["parent"]) for r in rows["sub_of"]) == [
        ("ecom-17-1-1", "ecom-17-1"), ("term-14-1", "term-14-0"), ("term-14-2", "term-14-0")]
    assert rows["proviso_of"] == [{"child": "term-14-2-proviso", "parent": "term-14-2"}]
