from build_item_categories import item_key


def test_item_key_strips_markers_and_spacing():
    assert item_key("별표 Ⅱ > 5. 공산품(34개 품목) > ⑪가  구  (3.-2)") == ("5. 공산품(34개 품목)", "가구")
    assert item_key("별표 Ⅱ > 5. 공산품(34개 품목) > (22)의   복   류") == ("5. 공산품(34개 품목)", "의복류")
    assert item_key("별표 Ⅱ > 4. 금융서비스 관련 > ④-1 상 품 권") == ("4. 금융서비스 관련", "상품권")


def test_item_key_strips_markers_inside_combined_names():
    assert item_key("별표 Ⅱ > 1. 농ㆍ수ㆍ축산물(7개 업종) > ①란류, ②육류")[1] == "란류,육류"
