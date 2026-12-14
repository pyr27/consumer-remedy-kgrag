"""정답 근거 표기 'a|b'(둘 중 하나면 충족) 읽기 — 명시 근거·필요 근거 공용 (12-04).

필요 근거(needed_gold_dev.csv)에서 쓰던 방식과 같다: 공백으로 나눈 한 칸이 근거 하나이고,
그 칸이 'a|b'이면 a나 b 가운데 하나가 있으면 그 근거가 충족된 것으로 센다(분모는 칸 수 그대로).
판정 프롬프트·채점 규칙은 바꾸지 않는다. 정답을 읽는 부분만 이 함수를 쓴다.
"""
from __future__ import annotations

from typing import Iterable


def alts(tok: str) -> list[str]:
    """한 칸 → 그 칸이 허용하는 ID 목록('a|b' → [a, b], 'a' → [a])."""
    return [u for u in tok.split("|") if u]


def members(tokens: Iterable[str] | str) -> list[str]:
    """칸 목록(또는 공백으로 이은 문자열) → 등장하는 모든 ID(순서 유지, 중복 제거). 말뭉치 대조·조항 표에 쓴다."""
    if isinstance(tokens, str):
        tokens = tokens.split()
    return list(dict.fromkeys(u for t in tokens for u in alts(t)))


def tok_hit(tok: str, pool) -> bool:
    """한 칸이 pool(인용 집합·묶음)에서 충족되는가."""
    return any(u in pool for u in alts(tok))
