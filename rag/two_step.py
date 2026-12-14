"""2단계 후보 (B) 두 단계 생성 (12-05, 규칙·프롬프트 전문은 docs/final_candidates.md 2절 (B) — 결과 전에 고정).

1차: Sonnet 5.5 medium, 시스템 EXTRACT_SYSTEM, 사용자 메시지는 생성과 같은 USER_TMPL → 적용 조항 JSON 목록.
2차: 시스템 = [p1b_rec(캐시), LIST_HEAD + 정리한 목록], 사용자 메시지 같음 → 답변.
"""
from __future__ import annotations

import json
import time

EXTRACT_SYSTEM = """당신은 소비자 분쟁 상담 답변을 쓰기 전에 근거 조항을 정리하는 담당자입니다.
사용자 메시지의 [상황]·[질문]을 읽고, [참고 자료]에 있는 조항 가운데 이 질문에 적용되는 조항을 고르십시오.

규칙
1. 조항 ID는 [참고 자료]에 대괄호로 적힌 ID를 그대로 씁니다. [참고 자료]에 없는 조항은 쓰지 않습니다.
2. 결론(청약철회·해제·해지·환급·위약금·교환·수리 등의 가부와 금액·기한)을 정하는 데 쓰이는 조항만 고릅니다. 예외·단서 조항이 결론을 바꿀 수 있으면 함께 고릅니다.
3. 조항마다 그 조항이 적용되는 조건(누가, 어떤 거래·물품에서, 어떤 경우에)을 조항 글에서 옮겨 적습니다.
4. 조항에 적힌 수치(기간·기한·비율·금액·횟수)를 그대로 적습니다. 없으면 빈 문자열로 둡니다.
5. 조항 글에 없는 내용을 보태지 않습니다. 최대 10개.

JSON으로만 답하십시오.
{"provisions": [{"id": "조항 ID", "conditions": "적용 조건", "numbers": "수치"}]}"""

LIST_HEAD = """[적용 조항 목록]
아래는 [참고 자료]에서 이 질문에 적용되는 조항과 그 적용 조건·수치를 먼저 정리한 목록입니다. 답변을 쓸 때 이 목록을 참고하되, 인용하는 조항의 내용은 [참고 자료]의 원문으로 확인하십시오."""

MODEL = "claude-sonnet-5-5"


def _stream(client, system, user: str, stage: str, qid: str | None, effort: str = "medium") -> dict:
    import anthropic

    from rag import calllog
    for attempt in range(4):
        t0, first, parts = time.time(), None, []
        try:
            with client.messages.stream(model=MODEL, max_tokens=16000, system=system, output_config={"effort": effort},
                                        messages=[{"role": "user", "content": user}]) as st:
                for delta in st.text_stream:
                    if first is None and delta.strip():
                        first = time.time()
                    parts.append(delta)
                final = st.get_final_message()
            break
        except anthropic.APIStatusError as e:
            if e.status_code not in (429, 500, 529) or attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))
    u = final.usage
    cw, cr = getattr(u, "cache_creation_input_tokens", 0) or 0, getattr(u, "cache_read_input_tokens", 0) or 0
    secs = time.time() - t0
    calllog.log(stage=stage, provider="anthropic", model=MODEL, tin=u.input_tokens + cw + cr, cached=cr, cache_write=cw,
                tout=u.output_tokens, seconds=secs, ttft=(first - t0) if first else None, qid=qid)
    return {"text": "".join(parts).strip(), "ttft": (first - t0) if first else None, "seconds": secs, "stop_reason": final.stop_reason,
            "usage": {"input": u.input_tokens, "cache_write": cw, "cache_read": cr, "output": u.output_tokens}}


def parse_list(text: str, pack_ids: set[str]) -> tuple[list[dict] | None, int]:
    """1차 출력 → (묶음 안 ID만 남긴 목록, 뺀 항목 수). 읽지 못하면 (None, 0)."""
    try:
        got = json.loads(text[text.find("{"):text.rfind("}") + 1])
        items = got["provisions"]
        assert isinstance(items, list)
    except Exception:
        return None, 0
    keep = [x for x in items if isinstance(x, dict) and str(x.get("id", "")).strip() in pack_ids]
    return keep, len(items) - len(keep)


def two_step(client, system_answer: str, user: str, pack_ids: set[str], qid: str | None = None) -> dict:
    s1 = _stream(client, EXTRACT_SYSTEM, user, "generate(two_step:1)", qid)
    lst, dropped = parse_list(s1["text"], pack_ids)
    tries = 1
    if lst is None:  # 한 번 더
        s1b = _stream(client, EXTRACT_SYSTEM, user, "generate(two_step:1retry)", qid)
        tries = 2
        lst, dropped = parse_list(s1b["text"], pack_ids)
        s1 = {**s1b, "seconds": s1["seconds"] + s1b["seconds"], "first_try": s1}
    block = json.dumps({"provisions": lst}, ensure_ascii=False, indent=1) if lst is not None else "(목록 없음)"
    system = [{"type": "text", "text": system_answer, "cache_control": {"type": "ephemeral"}},
              {"type": "text", "text": f"{LIST_HEAD}\n{block}"}]
    s2 = _stream(client, system, user, "generate(two_step:2)", qid)
    return {"text": s2["text"], "step1": {**s1, "parsed": lst is not None, "n_items": len(lst or []), "dropped": dropped, "tries": tries},
            "step2": s2, "t_first": s1["seconds"] + (s2["ttft"] or 0), "t_total": s1["seconds"] + s2["seconds"]}
