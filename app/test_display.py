import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.display import DISCLAIMER, cited_ids, compose, split_layers, visible_prefix  # noqa: E402


def test_visible_prefix_hides_tail_and_holds_back():
    t = "환불됩니다 [ecom-17-1].\n\n---\n결론 유형: 확정\n핵심 판단: 가능"
    assert visible_prefix(t) == "환불됩니다 [ecom-17-1]."
    assert visible_prefix("x" * 100) == "x" * 60
    assert visible_prefix("x" * 100, done=True) == "x" * 100
    assert visible_prefix("본문\n**결론 유형:** 조건부") == "본문"


def test_visible_prefix_keeps_ordinary_rule_line():
    t = "앞\n---\n뒤 문단입니다" + "가" * 50
    assert visible_prefix(t).startswith("앞\n---\n뒤")


def test_compose_layers_procedure_disclaimer():
    final = "가능합니다 [ecom-17-1] [stdg-b2-10].\n\n근거 층위: [법률] [ecom-17-1] / [고시·권고 기준] [stdg-b2-10]"
    body, groups = split_layers(final)
    assert body == "가능합니다 [ecom-17-1] [stdg-b2-10]." and groups == [("법률", ["ecom-17-1"]), ("고시·권고 기준", ["stdg-b2-10"])]
    out = compose(final, "**다음 절차**\n1. ...")
    assert "**법률**: [ecom-17-1]" in out and "강제되지는 않음" in out and out.endswith(DISCLAIMER) and "다음 절차" in out
    assert cited_ids(out) == ["ecom-17-1", "stdg-b2-10"]
