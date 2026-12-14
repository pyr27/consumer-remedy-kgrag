"""v2-final 온라인 경로(질문 하나 → 답변) + 속도 옵션 (12-05, 1단계).

    from rag.v2_online import answer
    out = answer(driver, client, "질문", parallel=True, cache_prompt=True)

v2-final(태그 `v2-final`)의 설정을 그대로 따른다: v2 복원 그래프(NEO4J_URI=bolt://localhost:7688), 라우터 analyze v2,
품목 판별 i4·gpt-4o(ITEM_VERSION=i4 ITEM_MODEL=gpt-4o — 이 모듈을 불러오기 전에 환경변수로 정한다), fill61 + 업종 자리(61 밖 최대 8,
상위 분쟁유형별 2행 — kg/build_parallel_packs.py와 같은 규칙), 프롬프트 p1b_rec, Sonnet 5.5 effort medium.

옵션(build_inputs·generate의 기본은 끔 = 고치기 전 순서와 같다. answer()의 기본은 둘 다 켬 = 설정 v2-final-b, 12-05 3단계):
  parallel     범위 판별(scope v2r2)·라우팅(analyze)·품목 판별(route_items)을 동시에 부른다. 셋은 서로의 결과를 쓰지 않으므로
               생성 입력(시스템·사용자 메시지)은 순서와 무관하다(rag/test_v2_online.py). 업종 자리 계산도 묶음 검색과 동시에.
  cache_prompt 생성 호출의 시스템 프롬프트 블록에 cache_control(ephemeral, 5분)을 건다. 보내는 글은 같다.
범위 판별이 in_scope가 아니면 생성하지 않고 scope만 돌려준다(화면에서는 기관 안내로 넘어가는 자리).
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

MODEL = "claude-sonnet-5-5"
EFFORT = "medium"


def _prep(driver, text: str, parallel: bool):
    from retrieve import CHAT_MODEL, _chat_json, analyze, route_items

    from pipeline.scope import llm_scope
    jobs = {"scope": lambda: llm_scope(text, _chat_json, CHAT_MODEL)["scope"],
            "info": lambda: analyze(driver, text),
            "items": lambda: route_items(driver, text)}
    if not parallel:
        return {k: f() for k, f in jobs.items()}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {k: ex.submit(f) for k, f in jobs.items()}
        return {k: f.result() for k, f in futs.items()}


def _slot(driver, text: str, info: dict, items: list[str], have: set[str]) -> list[str]:
    """업종 자리 — kg/build_parallel_packs.py의 규칙 그대로(품목 둘이면 4 + 4, 품목 안 hybrid 순위, 상위 분쟁유형별 2행)."""
    from pipeline.clarify_retrieve import item_rows
    return _slot_from_ranked(driver, items, {it: item_rows(driver, text, info, it, k=400) for it in items}, have)


def build_inputs(driver, question: str, background: str = "", parallel: bool = False, prompt: str = "p1b_rec") -> dict:
    """생성 직전까지: scope, 라우팅, 품목, 묶음, 시스템·사용자 메시지. 시간(초)도 함께."""
    import retrieve as R
    from evaluate_v2 import PROMPTS, USER_TMPL
    t0 = time.time()
    text = f"{background}\n{question}".strip()
    got = _prep(driver, text, parallel)
    t_prep = time.time() - t0
    out = {"scope": got["scope"], "categories": got["info"]["categories"], "items": got["items"], "t_prep": t_prep}
    if got["scope"] != "in_scope":
        out["t_inputs"] = time.time() - t0
        return out
    info, items = got["info"], got["items"] or []
    cats = info["categories"]
    routed_std = "dispute_standard" in cats

    def pack_job():
        return R.retrieve(driver, text, cats, rewrite=info, by_article=True, items=items if routed_std else None, fill=61)
    need_slot = bool(items) and not routed_std
    if parallel and need_slot:
        # 업종 자리는 fill61에 이미 든 단위를 빼고 고른다 → 품목 표 순위만 먼저 받아 두고, 겹침 제거는 묶음이 나온 뒤에(결과는 순서대로 계산한 것과 같다)
        from pipeline.clarify_retrieve import item_rows
        with ThreadPoolExecutor(max_workers=1 + len(items)) as ex:
            fp = ex.submit(pack_job)
            fr = {it: ex.submit(item_rows, driver, text, info, it, 400) for it in items}
            pack = fp.result()
            pre = {it: f.result() for it, f in fr.items()}
        slot = _slot_from_ranked(driver, items, pre, set(pack.unit_ids))
    else:
        pack = pack_job()
        slot = _slot(driver, text, info, items, set(pack.unit_ids)) if need_slot else []
    if slot:
        extra = [R.Item(u, "진입", "업종 자리") for u in slot]
        R.fill_text(driver, extra)
        pack.items.extend(extra)
    context = R.format_pack(pack)
    out.update({"unit_ids": pack.unit_ids, "item_slot": slot, "system": PROMPTS[prompt],
                "user": USER_TMPL.format(background=background, question=question, context=context),
                "t_inputs": time.time() - t0})
    return out


def _slot_from_ranked(driver, items: list[str], pre: dict, have: set[str]) -> list[str]:
    from pipeline import clarify as C
    from pipeline.clarify_retrieve import cap_by_type
    slot: list[str] = []
    per = C.ITEM_SLOTS // len(items)
    for it in items:
        ranked = [(u, s) for u, s in pre[it] if u not in have and u not in slot]
        slot += [u for u, _ in cap_by_type(driver, ranked, k=per)]
    return slot


def generate(client, system: str, user: str, cache_prompt: bool = False, model: str = MODEL, effort: str = EFFORT, on_text=None) -> dict:
    """스트리밍 생성. 반환: text, ttft(생성 호출 시작 → 첫 글자), seconds, usage(입력·캐시 쓰기·캐시 읽기·출력)."""
    from rag import calllog
    sys_param = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}] if cache_prompt else system
    t0, first, parts = time.time(), None, []
    with client.messages.stream(model=model, max_tokens=16000, system=sys_param, output_config={"effort": effort},
                                messages=[{"role": "user", "content": user}]) as st:
        for delta in st.text_stream:
            if first is None and delta.strip():
                first = time.time()
            parts.append(delta)
            if on_text:
                on_text(delta)
        final = st.get_final_message()
    u = final.usage
    cw, cr = getattr(u, "cache_creation_input_tokens", 0) or 0, getattr(u, "cache_read_input_tokens", 0) or 0
    secs = time.time() - t0
    calllog.log(stage=f"generate(v2_online:{'cache' if cache_prompt else 'nocache'})", provider="anthropic", model=model,
                tin=u.input_tokens + cw + cr, cached=cr, cache_write=cw, tout=u.output_tokens, seconds=secs,
                ttft=(first - t0) if first else None)
    return {"text": "".join(parts).strip(), "t_first_gen": (first - t0) if first else None, "t_gen": secs,
            "usage": {"input": u.input_tokens, "cache_write": cw, "cache_read": cr, "output": u.output_tokens}}


def answer(driver, client, question: str, background: str = "", parallel: bool = True, cache_prompt: bool = True) -> dict:
    """질문 → 답변(기본 = v2-final-b: v2-final + 동시 실행 + 시스템 프롬프트 캐시. 답변 입력은 v2-final과 같다). t_first = 질문을 받은 때부터 답변 첫 글자까지, t_total = 끝까지(초)."""
    t0 = time.time()
    inp = build_inputs(driver, question, background, parallel=parallel)
    if inp["scope"] != "in_scope":
        return {**inp, "text": None, "t_first": None, "t_total": time.time() - t0}
    g = generate(client, inp["system"], inp["user"], cache_prompt=cache_prompt)
    t_total = time.time() - t0
    return {**inp, **g, "t_first": (inp["t_inputs"] + g["t_first_gen"]) if g["t_first_gen"] is not None else None, "t_total": t_total}
