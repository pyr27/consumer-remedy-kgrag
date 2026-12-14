"""되묻기(확인 질문) v1 — 카탈로그 읽기, 고른 결과 거르기, 응답 반영 (12-03 뼈대, 설계 docs/clarify_v1.md).

카탈로그 내용에는 의존하지 않는다: 항목은 data/clarify_catalog.csv(저자 검수본)에서만 오고, 이 파일에는 항목이 없다.
모델은 카탈로그에서 고르기만 한다(질문 문장·선택지를 쓰지 않는다). 업종 질문(kind=items)만 선택지를 품목 판별 후보로 채운다.

카탈로그 열
    id, 우선순위(작을수록 먼저), 사실 이름, 질문 문장, 선택지('|' 구분), 선택지가 뜻하는 법적 사실('|' 구분, 선택지와 같은 순서),
    쓰는 거래 유형(공백 구분 Category id 또는 '전체'), 쓰는 품목(품목 id 접두, 공백 구분 — 비면 조건 없음. 예: 'item-04' = 공산품으로 판별된 질문에만),
    근거 조문 ID(공백 구분), 출처, 저자 판정, 메모
  '선택지가 뜻하는 법적 사실'의 한 칸 = '사실 문장 [코드]'. 코드는 없어도 되고, 쉼표로 여러 개:
    route=X        거래 방식 유형(METHOD_CATS) 가운데 X만 남긴다(다른 방식 유형은 뺀다). X가 none이면 방식 유형을 모두 뺀다
    route+=X       유형 X를 더한다          route-=X    유형 X를 뺀다
  업종 질문은 '선택지' 칸에 ITEMS_MARK만 적는다 → 선택지 = 품목 판별 후보 상위 4개 이름 + '목록에 없음'.
모든 질문에 '모르겠어요'가 코드로 붙는다(카탈로그에 적지 않는다).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "data" / "clarify_catalog.csv"
UNKNOWN = "모르겠어요"
NONE_OF = "목록에 없음"
NONE_LABEL = "제시된 후보에 해당 없음"   # '목록에 없음'을 고르면 [확인된 사실]에 이 문구로 넣는다
ITEMS_MARK = "(품목 판별 후보)"
MAX_QUESTIONS = 3
ITEM_CANDIDATES = 4
ITEM_SLOTS = 8                      # 업종을 고른 경우에만 채우는 품목 기준 자리(12-03 저자 결정 3)
METHOD_CATS = ("ecommerce", "door_sales")   # 계약 방식으로 갈리는 거래 유형
COLS = ["id", "우선순위", "사실 이름", "질문 문장", "선택지", "선택지가 뜻하는 법적 사실", "쓰는 거래 유형", "쓰는 품목", "근거 조문 ID", "출처", "저자 판정", "메모"]
_CODE = re.compile(r"\[([^\]]*)\]\s*$")
_OP = re.compile(r"^route(=|\+=|-=)([a-z_]+)$")


def _split(cell: str) -> list[str]:
    return [x.strip() for x in (cell or "").split("|") if x.strip()]


def parse_effect(cell: str) -> dict:
    """'방문판매에 해당 [route=door_sales]' → {"fact": "방문판매에 해당", "ops": [("=", "door_sales")]}"""
    m = _CODE.search(cell)
    ops = []
    if m:
        for c in filter(None, (x.strip() for x in m.group(1).split(","))):
            mo = _OP.match(c)
            if not mo:
                raise ValueError(f"읽을 수 없는 코드: {c}")
            ops.append((mo.group(1), mo.group(2)))
    return {"fact": (cell[:m.start()] if m else cell).strip(), "ops": ops}


def load_catalog(path: Path = CATALOG, approved_only: bool = True) -> list[dict]:
    """저자 판정이 y인 항목만(approved_only). 파일이 없으면 빈 목록 — 되묻기는 질문 0개로 동작한다."""
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if approved_only and (r.get("저자 판정") or "").strip().lower() != "y":
            continue
        kind = "items" if (r["선택지"] or "").strip() == ITEMS_MARK else "fixed"
        out.append({"id": r["id"].strip(), "priority": int(r["우선순위"]), "fact": r["사실 이름"].strip(), "question": r["질문 문장"].strip(),
                    "kind": kind, "choices": [] if kind == "items" else _split(r["선택지"]),
                    "effects": [] if kind == "items" else [parse_effect(x) for x in _split(r["선택지가 뜻하는 법적 사실"])],
                    "cats": set() if (r["쓰는 거래 유형"] or "").strip() in ("전체", "") else set(r["쓰는 거래 유형"].split()),
                    "item_prefix": (r.get("쓰는 품목") or "").split(), "basis": (r["근거 조문 ID"] or "").split()})
    return sorted(out, key=lambda c: (c["priority"], c["id"]))


def validate(catalog: list[dict], valid_ids: set[str], category_ids: set[str]) -> list[str]:
    """형식 오류 목록(없으면 빈 목록). 카탈로그 검수본을 받을 때와 테스트에서 부른다."""
    err, seen = [], set()
    for c in catalog:
        if c["id"] in seen:
            err.append(f"{c['id']}: id 중복")
        seen.add(c["id"])
        if not c["question"].endswith("?"):
            err.append(f"{c['id']}: 질문 문장이 물음표로 끝나지 않음")
        if c["kind"] == "fixed":
            if not 2 <= len(c["choices"]) <= 5:
                err.append(f"{c['id']}: 선택지 {len(c['choices'])}개(2~5개여야 함)")
            if len(c["effects"]) != len(c["choices"]):
                err.append(f"{c['id']}: 선택지 {len(c['choices'])}개인데 법적 사실 {len(c['effects'])}개")
            if UNKNOWN in c["choices"] or NONE_OF in c["choices"]:
                err.append(f"{c['id']}: '{UNKNOWN}'·'{NONE_OF}'는 코드가 붙인다(카탈로그에 적지 않음)")
            if len(set(c["choices"])) != len(c["choices"]):
                err.append(f"{c['id']}: 선택지 라벨 중복")
            for e in c["effects"]:
                err += [f"{c['id']}: 없는 거래 유형 {x}" for _, x in e["ops"] if x != "none" and x not in category_ids]
        err += [f"{c['id']}: 말뭉치에 없는 근거 조문 {b}" for b in c["basis"] if b not in valid_ids]
        err += [f"{c['id']}: 없는 거래 유형 {x}" for x in c["cats"] if x not in category_ids]
    return err


# --------------------------------------------------------------------------- #
# 고르기: 프롬프트(초안 — 저자 확인 전에는 평가에 쓰지 않는다)와 출력 거르기
# --------------------------------------------------------------------------- #
SELECT_PROMPT = """당신은 소비자 상담 접수 담당자입니다. 아래 [질문]에 답하기 전에 사용자에게 되물어야 할 사실이 있는지 판단합니다.
되물을 수 있는 사실은 [확인 목록]에 있는 것뿐입니다. 목록에 없는 것은 묻지 않습니다.

판단 기준
1. 기본은 "묻지 않는다"입니다. 대부분의 질문은 되묻지 않고 답할 수 있습니다.
2. needed = true는 다음을 모두 만족할 때만입니다.
   - 그 사실이 [질문]에 적혀 있지 않고, 적힌 내용으로 미루어 알 수도 없다.
   - 그 사실이 어느 쪽이냐에 따라 질문의 핵심 물음(할 수 있는가 / 얼마인가 / 누가 부담하는가)에 대한 결론이 달라진다.
3. 그 사실이 [질문]에 이미 적혀 있거나 적힌 내용으로 미루어 알 수 있으면, stated에 그 근거가 되는 질문의 구절을 한 글자도 바꾸지 말고 옮겨 적고(이어진 한 구절, 짧게) needed는 false로 합니다. 그렇지 않으면 stated는 빈 문자열입니다.
4. 금액의 세부, 덧붙일 수 있는 다른 구제 수단, 증빙 보관처럼 결론을 가르지 않는 것은 needed = false입니다.
5. 확신이 서지 않으면 needed = false입니다.
6. needed를 true로 하려는 항목은, 그 질문의 선택지 가운데 하나를 [질문]만 읽고 고를 수 있는지 다시 확인하십시오. 고를 수 있으면 이미 적혀 있는 것이므로 needed는 false이고 stated에 그 근거 구절을 옮겨 적습니다.

[확인 목록]
{catalog}

[시스템이 판별한 거래 유형]
{cats}

[질문]
{question}

needed가 true이거나 stated가 있는 항목만 JSON으로 답하십시오(나머지 항목은 쓰지 않습니다. 해당 항목이 없으면 빈 목록). 설명은 쓰지 않습니다:
{{"items": [{{"id": "...", "needed": true 또는 false, "stated": "질문에서 옮겨 적은 구절 또는 빈 문자열"}}]}}"""
SELECT_VERSION = "s3"  # s1 초안, s2 3번 교체(12-03), s3 출력 줄이기 + 6번(12-03 저자 결정)


def catalog_for(catalog: list[dict], cats: list[str], items: list[str] | None = None) -> list[dict]:
    """그 거래 유형(과, 조건이 있으면 판별된 품목)에서 쓰는 항목만."""
    cs = set(cats or [])
    return [c for c in catalog if (not c["cats"] or c["cats"] & cs)
            and (not c.get("item_prefix") or any(i.startswith(p + "-") or i == p for i in (items or []) for p in c["item_prefix"]))]


def select_prompt(catalog: list[dict], question: str, cats: list[str], items: list[str] | None = None) -> str:
    lines = [f"- {c['id']}: {c['fact']} — 물을 때의 질문 \"{c['question']}\""
             + f" (선택지: {' / '.join(c['choices'])})" for c in catalog_for(catalog, cats, items) if c["kind"] == "fixed"]  # 업종 질문은 코드가 띄운다(12-03 결정)
    return SELECT_PROMPT.format(catalog="\n".join(lines) or "(없음)", cats=", ".join(cats or []) or "(없음)", question=question)


def _norm(t: str) -> str:
    return re.sub(r"\s+", "", t or "")


def filter_selection(got: dict, catalog: list[dict], question: str, cats: list[str], max_n: int = MAX_QUESTIONS,
                     items: list[str] | None = None, item_entry: dict | None = None) -> tuple[list[dict], list[dict]]:
    """모델 출력 → (물을 항목, 버린 기록). 애매하면 묻지 않는다.
    버리는 경우: 목록에 없는 id / 그 거래 유형에서 안 쓰는 항목 / needed가 참이 아님 / stated가 있음(질문에 이미 있음) /
    stated가 질문의 부분 문자열이 아님(지어낸 구절 — 판단을 믿을 수 없으므로 버림) / 상한 초과."""
    # 업종 질문(kind=items)은 모델이 고르지 않는다: 업종 후보가 2개 이상일 때 호출한 쪽이 item_entry로 넘기면 그대로 넣는다(stated 거르기 없음).
    usable = {c["id"]: c for c in catalog_for(catalog, cats, items) if c["kind"] == "fixed"}
    item_ids = {c["id"] for c in catalog if c["kind"] == "items"}
    known = {c["id"] for c in catalog}
    keep, dropped, seen = [], [], set()
    for it in (got or {}).get("items") or []:
        i = str(it.get("id", "")).strip()
        stated = str(it.get("stated") or "").strip()
        why = "" if i in usable else ("업종 질문은 코드가 띄움" if i in item_ids else "목록에 없는 id" if i not in known else "이 거래 유형·품목에서 쓰지 않는 항목")
        if not why and i in seen:
            why = "같은 id 중복"
        if not why and stated and _norm(stated) not in _norm(question):
            why = "지어낸 구절(stated가 질문에 없음)"
        if not why and stated:
            why = "질문에 이미 있음"
        if not why and it.get("needed") is not True:
            why = "필요 없음"
        seen.add(i)
        if why:
            dropped.append({"id": i, "why": why, "stated": stated})
        else:
            keep.append(usable[i])
    if item_entry is not None:
        keep.append(item_entry)
    keep.sort(key=lambda c: (c["priority"], c["id"]))
    dropped += [{"id": c["id"], "why": f"상한 {max_n}개 초과", "stated": ""} for c in keep[max_n:]]
    return keep[:max_n], dropped


def build_questions(selected: list[dict], item_candidates: list[dict] | None = None) -> list[dict]:
    """화면·응답기에 내는 질문. item_candidates = [{"id": "item-08-04", "name": "인터넷콘텐츠업"}, ...](업종 질문용).
    후보가 2개 미만이면 업종 질문은 내지 않는다(고를 것이 없다)."""
    out = []
    for c in selected:
        if c["kind"] == "items":
            cand = (item_candidates or [])[:ITEM_CANDIDATES]
            if len(cand) < 2:
                continue
            out.append({"id": c["id"], "fact": c["fact"], "question": c["question"], "kind": "items",
                        "choices": [x["name"] for x in cand] + [NONE_OF, UNKNOWN], "item_ids": [x["id"] for x in cand]})
        else:
            out.append({"id": c["id"], "fact": c["fact"], "question": c["question"], "kind": "fixed", "choices": c["choices"] + [UNKNOWN]})
    return out


# --------------------------------------------------------------------------- #
# 응답 반영
# --------------------------------------------------------------------------- #
def apply_answers(questions: list[dict], answers: dict[str, str], catalog: list[dict], cats: list[str]) -> dict:
    """answers = {질문 id: 고른 라벨}. 라벨이 선택지에 없거나 응답이 없으면 '모르겠어요'로 본다.
    돌려줌: confirmed [{id, fact, label, legal}], unknown [{id, fact}], cats(바뀐 거래 유형), item(고른 업종 id 또는 None),
            rerouted(거래 유형이 바뀌었거나 업종을 골랐는가), invalid(선택지에 없던 라벨 수)."""
    by_id = {c["id"]: c for c in catalog}
    new = list(cats or [])
    confirmed, unknown, item, invalid = [], [], None, 0
    for q in questions:
        label = (answers or {}).get(q["id"], UNKNOWN)
        if label not in q["choices"]:
            invalid += 1
            label = UNKNOWN
        if label == UNKNOWN:
            unknown.append({"id": q["id"], "fact": q["fact"]})
            continue
        if q["kind"] == "items":
            if label == NONE_OF:
                confirmed.append({"id": q["id"], "fact": q["fact"], "label": NONE_LABEL, "legal": "제시한 업종 가운데 해당 없음"})  # 업종 자리는 쓰지 않는다(item = None)
            else:
                item = q["item_ids"][q["choices"].index(label)]
                confirmed.append({"id": q["id"], "fact": q["fact"], "label": label, "legal": f"업종: {label}"})
            continue
        eff = by_id[q["id"]]["effects"][q["choices"].index(label)]
        for op, x in eff["ops"]:
            if op == "=":
                new = [c for c in new if c not in METHOD_CATS] + ([] if x == "none" else [x])
            elif op == "+=" and x not in new:
                new.append(x)
            elif op == "-=":
                new = [c for c in new if c != x]
        confirmed.append({"id": q["id"], "fact": q["fact"], "label": label, "legal": eff["fact"]})
    return {"confirmed": confirmed, "unknown": unknown, "cats": new, "item": item,
            "rerouted": set(new) != set(cats or []) or item is not None, "invalid": invalid}


def fact_block(confirmed: list[dict], unknown: list[dict]) -> str:
    """생성 입력과 채점 입력(질문 칸)에 붙이는 확인 문답 블록. 둘 다 비면 빈 문자열(되묻기 없는 쪽과 입력이 같아진다)."""
    out = []
    if confirmed:
        out.append("[확인된 사실]\n" + "\n".join(f"- {c['fact']}: {c['label']}" for c in confirmed))
    if unknown:
        out.append("[확인되지 않은 사실]\n" + "\n".join(f"- {u['fact']}" for u in unknown))
    return "\n".join(out)


# 생성 프롬프트에 더하는 문장(초안 — 저자 확인 전에는 평가에 쓰지 않는다). 확인 문답 블록이 있을 때만 시스템 프롬프트 끝에 붙인다.
FACT_RULES = """

[확인된 사실 쓰는 법]
사용자 메시지에 [확인된 사실]이 있으면 질문에 적힌 사실과 똑같이 취급하십시오. 확인된 사실과 맞지 않는 경우에 대한 설명은 쓰지 마십시오. [확인되지 않은 사실]에 적힌 것만 결론의 조건으로 남길 수 있고, 그때는 그 사실이 어느 쪽이면 결론이 어떻게 달라지는지만 짧게 쓰십시오. 확인된 사실이 법률상 무엇에 해당하는지는 [참고 자료]의 조문으로 판단하십시오."""
