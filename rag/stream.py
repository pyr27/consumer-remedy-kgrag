"""Sonnet 스트리밍 호출 + 첫 글자까지 시간(ttft) 측정 (12-03). 평가·측정 스크립트용 — 화면은 app/app.py가 직접 스트리밍한다.

    text, (tin, tout), ttft = stream_sonnet(system, user, model="claude-sonnet-5-5", effort="high")

ttft = 요청을 보낸 때부터 답변 글(text)의 첫 조각이 올 때까지(초). 추론(thinking) 조각은 세지 않는다 — 화면에 나가는 것은 글뿐이다.
호출은 calllog에 stage 'generate(stream)'으로 남는다(ttft 칸 포함).
"""
from __future__ import annotations

import time


def stream_sonnet(system: str, user: str, model: str = "claude-sonnet-5-5", effort: str = "high", client=None, stage: str = "generate(stream)"):
    import anthropic

    from rag import calllog
    client = client or anthropic.Anthropic()
    for attempt in range(4):
        t0, first, parts = time.time(), None, []
        try:
            with client.messages.stream(model=model, max_tokens=16000, system=system, output_config={"effort": effort},
                                        messages=[{"role": "user", "content": user}]) as st:
                for delta in st.text_stream:
                    if first is None and delta.strip():
                        first = time.time()
                    parts.append(delta)
                final = st.get_final_message()
            break
        except anthropic.APIStatusError as e:  # 과부하·일시 오류만 재시도
            if e.status_code not in (429, 500, 529) or attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))
        except Exception as e:  # 연결 끊김(스트림 도중 ReadError 등, 12-05 추가) — 같은 요청을 처음부터 다시 보낸다
            if not (isinstance(e, anthropic.APIConnectionError) or type(e).__name__ in ("ReadError", "RemoteProtocolError", "ConnectError", "ReadTimeout")) or attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))
    ttft = (first - t0) if first else None
    calllog.log(stage=stage, provider="anthropic", model=model, tin=final.usage.input_tokens, tout=final.usage.output_tokens,
                seconds=time.time() - t0, ttft=ttft)
    return "".join(parts).strip(), (final.usage.input_tokens, final.usage.output_tokens), ttft
