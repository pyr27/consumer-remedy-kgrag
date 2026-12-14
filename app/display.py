"""Chainlit 화면용 순수 함수 (11-21). 테스트: python -m pytest -q app"""

from __future__ import annotations

import re

DISCLAIMER = ("※ 이 답변은 법령·고시 조항을 근거로 한 일반 정보이며 **법률자문이 아닙니다.** 실제 사안의 판단은 계약 내용과 사실관계에 따라 달라질 수 있으니, "
              "중요한 결정 전에는 1372 소비자상담센터나 법률 전문가와 상담하십시오.")
WELCOME = ("안녕하세요. 전자상거래 환불·청약철회, 방문판매, 헬스장·필라테스·학습지 같은 계속거래 해지, 약관, 제품 하자 보상 기준에 대해 "
           "법령 조항을 근거로 안내합니다. 의료·보험·교통사고·전세 같은 분야는 판단 대신 담당 기관을 안내합니다.\n\n" + DISCLAIMER)
LAYER_NOTE = {"고시·권고 기준": " (공정위 고시·분쟁해결기준: 합의·권고의 기준이며 법률처럼 강제되지는 않음)"}

# 꼬리 블록 시작: '---' 줄 또는 '결론 유형:' 줄 (pipeline.nodes.parse_tail과 같은 기준)
_TAIL_START = re.compile(r"(?m)^\s*-{3,}\s*$\s*^\s*[*#>\-\s]*결론\s*유형|^\s*[*#>\-\s]*결론\s*유형\s*[:：]")
HOLD_BACK = 40  # 스트리밍 중 꼬리 블록 머리가 잠깐 보이지 않게 끝 40자는 보류


def visible_prefix(text: str, done: bool = False) -> str:
    """스트리밍 중 화면에 보여도 되는 앞부분. 꼬리 블록이 시작되면 그 앞까지, 아니면 끝 HOLD_BACK자를 남긴다."""
    m = _TAIL_START.search(text)
    if m:
        return text[:m.start()].rstrip()
    if done:
        return text
    return text[:max(0, len(text) - HOLD_BACK)]


def split_layers(final_answer: str) -> tuple[str, list[tuple[str, list[str]]]]:
    """render()가 붙인 '근거 층위: [법률] [a] [b] / [시행령] [c]' → (본문, [(층위, [ID...])])."""
    body, sep, footer = final_answer.rpartition("\n\n근거 층위: ")
    if not sep:
        return final_answer, []
    groups = []
    for part in footer.split(" / "):
        m = re.match(r"\[([^\]]+)\]\s*(.*)", part.strip())
        if m:
            groups.append((m.group(1), re.findall(r"\[([^\]]+)\]", m.group(2))))
    return body, groups


def layer_section(groups: list[tuple[str, list[str]]]) -> str:
    if not groups:
        return ""
    lines = ["**근거 층위** (조항 ID를 누르면 원문이 열립니다)"]
    for name, ids in groups:
        lines.append(f"- **{name}**{LAYER_NOTE.get(name, '')}: " + " ".join(f"[{u}]" for u in ids))
    return "\n".join(lines)


def compose(final_answer: str, procedure: str) -> str:
    body, groups = split_layers(final_answer)
    parts = [body.strip(), layer_section(groups), procedure.strip(), "---\n" + DISCLAIMER]
    return "\n\n".join(p for p in parts if p)


ID_RE = re.compile(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]")


def cited_ids(text: str) -> list[str]:
    return list(dict.fromkeys(ID_RE.findall(text)))
