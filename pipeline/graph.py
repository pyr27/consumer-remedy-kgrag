"""LangGraph 조립 (11-21). 재검색 노드 없음.

    scope ─┬─(gate_scope 이고 in_scope 아님)→ guide → END
           └→ retrieve → generate → verify_code → verify_llm → plan ─┬─(재생성 사유 있고 Sonnet 2회 미만)→ generate
                                                                   └→ finalize → END
평가 모드(gate_scope=False)에서는 scope를 기록만 하고 분기하지 않는다: FAQ 문항은 모두 범위 안이고,
scope 오판(11-09 v3: 약관 문항 3/42)이 루프 효과와 섞이지 않게 하기 위해서다.
"""

from __future__ import annotations

import time

from langgraph.graph import END, START, StateGraph

from . import clarify as C

from .nodes import (HOLD_TEMPLATE, PARTIAL_NOTE, REGEN_EXCEPTION, REGEN_UNVERIFIED, TAIL_INSTRUCTION, Deps,
                    build_verify_prompt, decide, parse_tail, parse_verify, render, unverified_failed, verify_code)
from .procedure import guide_text, procedure_text
from .state import LoopState

# 아래 GUIDE_TEXT는 11-21 저녁부터 pipeline/procedure.guide_text(유형별 기관 안내)로 대체. 호환용으로만 남김
GUIDE_TEXT = ("이 질문은 이 시스템이 법령 근거로 판단하는 범위(전자상거래·방문판매·계속거래·약관·품목별 분쟁해결기준) 밖입니다.\n"
              "- 다음 행동: 1372 소비자상담센터 또는 해당 분야 담당 기관에 문의하십시오.")


def build(deps: Deps, gate_scope: bool = False, clarify: bool = False, verify: bool = True, catalog: list[dict] | None = None):
    """clarify=False, verify=True(기본)면 11-21 그래프 그대로다(v1 경로).
    clarify=True: scope → route → (retrieve ∥ clarify_select) → ask(질문이 있으면 interrupt로 멈춤) → apply(응답 반영, 필요 시 재검색) → generate …
        멈춘 그래프는 같은 thread_id로 Command(resume={질문 id: 라벨})을 넣어 이어 간다. 체크포인터는 InMemorySaver.
        deps.extra: "clarify_select"(질문, 거래 유형, 판별된 품목 → 모델 JSON), "item_candidates"(질문 → [{id, name}]), "route_items"(질문 → 판별된 품목 id) — 없으면 질문 0개.
        get_pack은 state의 route_override·clarify_item을 보고 다시 검색한다.
    verify=False: 꼬리 블록·검증 없이 generate → finalize(답변 그대로). evaluate_v2.py 경로의 답변과 같은 조건으로 비교할 때."""
    system = deps.system + (TAIL_INSTRUCTION if verify else "")
    catalog = (C.load_catalog() if catalog is None else catalog) if clarify else []

    def n_scope(s: LoopState) -> dict:
        return {"scope": deps.scope(f"{s.get('background', '')}\n{s['question']}".strip()),
                "answers": [], "tails": [], "code_checks": [], "llm_checks": [], "regen_reasons": [], "calls": []}

    def n_guide(s: LoopState) -> dict:
        gtype = deps.guide_type(f"{s.get('background', '')}\n{s['question']}".strip())
        text = guide_text(gtype)
        return {"final_answer": text, "first_answer": text, "final_type": "보류", "final_action": "guide",
                "guide_type": gtype, "procedure": ""}

    def n_retrieve(s: LoopState) -> dict:
        pack, context = deps.get_pack(dict(s))
        cats = deps.route(f"{s.get('background', '')}\n{s['question']}".strip())
        return {"pack": pack, "context": context, "categories": cats}

    def n_generate(s: LoopState) -> dict:
        block = s.get("fact_block") or ""
        user = deps.user_tmpl.format(background=s.get("background", ""), question=s["question"] + (f"\n\n{block}" if block else ""), context=s["context"])
        sysmsg = system + (C.FACT_RULES if block else "")
        if s["answers"]:  # 재생성: 직전 답변 + 검증 지시
            body, tail = parse_tail(s["answers"][-1])
            notes = []
            reasons = s["regen_reasons"]
            if any(r in reasons for r in ("code1", "code2", "unsupported")):
                code, llm = s["code_checks"][-1], s["llm_checks"][-1]
                why = []
                if "code1" in reasons:
                    why.append(f"참고 자료에 없는 조항 인용 {code['invalid'] + code['outside']}")
                if "code2" in reasons:
                    why.append("핵심 근거가 없거나 꼬리 블록을 읽을 수 없음")
                if "unsupported" in reasons and llm:
                    why.append(f"인용 조항이 판단을 뒷받침하지 않음({llm.get('reason', '')})")
                notes.append(REGEN_UNVERIFIED.format(claim=tail.get("claim") or "(핵심 판단)", why="; ".join(why)))
            if "exception" in reasons:
                notes.append(REGEN_EXCEPTION.format(ids=" ".join(f"[{x}]" for x in s["code_checks"][-1]["exc_unreviewed"])))
            user += f"\n\n[직전 답변]\n{body}\n\n" + "\n\n".join(notes)
        t0 = time.time()
        text, (tin, tout) = deps.sonnet(sysmsg, user)
        return {"answers": s["answers"] + [text], "timings": {"generate": round(time.time() - t0, 2)},
                "calls": s["calls"] + [{"model": deps.sonnet_model, "kind": "generate" if not s["answers"] else "regenerate",
                                        "tokens_in": tin, "tokens_out": tout}]}

    def n_verify_code(s: LoopState) -> dict:
        body, tail = parse_tail(s["answers"][-1])
        exc = deps.exceptions_of(tail.get("key_ids") or [])
        return {"tails": s["tails"] + [tail],
                "code_checks": s["code_checks"] + [verify_code(body, tail, s["pack"], deps.valid_ids, exc)]}

    def n_verify_llm(s: LoopState) -> dict:
        tail = s["tails"][-1]
        if not tail.get("ok") or tail.get("type") == "보류" or not tail.get("claim"):
            return {"llm_checks": s["llm_checks"] + [None]}
        prompt = build_verify_prompt(f"{s.get('background', '')}\n{s['question']}".strip(), tail["claim"],
                                     tail.get("key_ids") or [], s["pack"])
        got = parse_verify(deps.mini_json(prompt))
        return {"llm_checks": s["llm_checks"] + [got],
                "calls": s["calls"] + [{"model": deps.mini_model, "kind": "verify", "tokens_in": 0, "tokens_out": 0}]}

    def n_plan(s: LoopState) -> dict:
        if len(s["answers"]) >= deps.max_sonnet or len(s["answers"]) > 1:
            return {}
        return {"regen_reasons": decide(s["code_checks"][-1], s["llm_checks"][-1], s["tails"][-1])}

    def route_plan(s: LoopState) -> str:
        # 생성기 호출 수는 kind로 센다(생성기·검증기가 둘 다 gpt-4o-mini일 때 model로 세면 검증 호출이 섞인다)
        n_sonnet = sum(c["kind"] in ("generate", "regenerate") for c in s["calls"])
        if len(s["answers"]) == 1 and s["regen_reasons"] and n_sonnet < deps.max_sonnet:
            return "generate"
        return "finalize"

    def n_finalize(s: LoopState) -> dict:
        body1, tail1 = parse_tail(s["answers"][0])
        first = render(body1, tail1)
        body, tail = parse_tail(s["answers"][-1])
        code, llm = s["code_checks"][-1], s["llm_checks"][-1]
        partial = llm is not None and llm["support"] == "partial" and tail.get("type") == "확정"
        note = PARTIAL_NOTE.format(terms=(" 확인할 사항: " + ", ".join(llm["missing_terms"])) if partial and llm["missing_terms"] else "") \
            if partial else ""
        if len(s["answers"]) == 1:
            action = "partial_to_conditional" if partial else "none"
            final = render(body, tail, note) if partial else first
            ftype = "조건부" if partial else (tail.get("type") or "보류")
        elif unverified_failed(code, llm, tail):
            pack_ids = {p["unit_id"] for p in s["pack"]}
            ok_ids = [k for k in (tail.get("key_ids") or []) if k in pack_ids]
            final = HOLD_TEMPLATE.format(
                confirmed=("인용 가능한 조항 " + " ".join(f"[{k}]" for k in ok_ids)) if ok_ids else "자료에서 확인된 판단 없음",
                unconfirmed=tail1.get("claim") or "질문의 핵심 판단")
            final += render("", {"key_ids": ok_ids})
            action, ftype = "regen_to_hold", "보류"
        else:
            final = render(body, tail, note)
            action = "regen_partial_to_conditional" if partial else "regen_ok"
            ftype = "조건부" if partial else (tail.get("type") or "보류")
        return {"final_answer": final, "first_answer": first, "final_type": ftype, "final_action": action,
                "procedure": procedure_text(s.get("categories") or [], ftype)}

    # ---- 되묻기 노드 ----
    def _text(s: LoopState) -> str:
        return f"{s.get('background', '')}\n{s['question']}".strip()

    def n_route(s: LoopState) -> dict:
        t0 = time.time()
        return {"categories": deps.route(_text(s)), "timings": {"route": round(time.time() - t0, 2)}}

    def n_retrieve_c(s: LoopState) -> dict:
        t0 = time.time()
        pack, context = deps.get_pack(dict(s))
        return {"pack": pack, "context": context, "timings": {"retrieve": round(time.time() - t0, 2)}}

    def n_select(s: LoopState) -> dict:
        t0 = time.time()
        cats = s.get("categories") or []
        sel = deps.extra.get("clarify_select")
        items = deps.extra["route_items"](_text(s)) if "route_items" in deps.extra else []  # 판별된 품목(카탈로그의 '쓰는 품목' 조건용)
        usable = C.catalog_for(catalog, cats, items)
        if not catalog or sel is None or not usable:
            return {"clarify_questions": [], "clarify_dropped": [], "timings": {"select": 0.0}}
        # 업종 질문과 업종 자리는 기본 끔(12-03 저자 결정: 예비 결과로만 기록). deps.extra["clarify_items"]가 참일 때만 쓴다
        entry = next((c for c in usable if c["kind"] == "items"), None) if deps.extra.get("clarify_items") else None
        tm = {}

        def timed(key, fn):
            t = time.time()
            out = fn()
            tm[key] = round(time.time() - t, 2)
            return out
        # 고르기(모델)와 업종 후보(모델)는 서로 기다리지 않으므로 함께 부른다. 업종 질문은 후보가 2개 이상일 때 코드가 띄운다
        from concurrent.futures import ThreadPoolExecutor
        import contextvars
        with ThreadPoolExecutor(2) as ex:
            f_sel = ex.submit(contextvars.copy_context().run, timed, "select_model", lambda: sel(_text(s), cats, items) if any(c["kind"] == "fixed" for c in usable) else {})
            f_cand = ex.submit(contextvars.copy_context().run, timed, "item_candidates", lambda: deps.extra["item_candidates"](_text(s)) if entry and "item_candidates" in deps.extra else [])
            raw, cand = f_sel.result(), f_cand.result()
        chosen, dropped = C.filter_selection(raw, catalog, _text(s), cats, items=items, item_entry=entry if len(cand) >= 2 else None)
        return {"clarify_questions": C.build_questions(chosen, cand), "clarify_dropped": dropped,
                "timings": {"select": round(time.time() - t0, 2), **tm, "n_item_candidates": len(cand)}}

    def n_ask(s: LoopState) -> dict:
        qs = s.get("clarify_questions") or []
        if not qs:
            return {"clarify_answers": {}}
        from langgraph.types import interrupt
        return {"clarify_answers": interrupt({"questions": qs}) or {}}

    def n_apply(s: LoopState) -> dict:
        qs = s.get("clarify_questions") or []
        if not qs:
            return {"confirmed_facts": [], "unknown_facts": [], "fact_block": ""}
        cats = s.get("categories") or []
        r = C.apply_answers(qs, s.get("clarify_answers") or {}, catalog, cats)
        out = {"confirmed_facts": r["confirmed"], "unknown_facts": r["unknown"], "fact_block": C.fact_block(r["confirmed"], r["unknown"])}
        if r["rerouted"]:
            t0 = time.time()
            pack, context = deps.get_pack({**s, "route_override": r["cats"], "clarify_item": r["item"] or ""})
            out.update({"pack": pack, "context": context, "categories": r["cats"], "route_override": r["cats"], "clarify_item": r["item"] or "",
                        "rerouted": {"before": cats, "after": r["cats"], "item": r["item"]},
                        "timings": {"apply_retrieve": round(time.time() - t0, 2)}})
        return out

    def n_finalize_plain(s: LoopState) -> dict:
        return {"final_answer": s["answers"][-1], "first_answer": s["answers"][0], "final_type": "", "final_action": "none", "procedure": ""}

    if clarify or not verify:
        g = StateGraph(LoopState)
        nodes = [("scope", n_scope), ("guide", n_guide), ("generate", n_generate)]
        nodes += [("route", n_route), ("retrieve", n_retrieve_c), ("clarify_select", n_select), ("ask", n_ask), ("apply", n_apply)] if clarify else [("retrieve", n_retrieve)]
        nodes += [("verify_code", n_verify_code), ("verify_llm", n_verify_llm), ("plan", n_plan), ("finalize", n_finalize)] if verify else [("finalize", n_finalize_plain)]
        for name, fn in nodes:
            g.add_node(name, fn)
        g.add_edge(START, "scope")
        first = "route" if clarify else "retrieve"
        g.add_conditional_edges("scope", lambda s: "guide" if gate_scope and s["scope"] != "in_scope" else first, {"guide": "guide", first: first})
        g.add_edge("guide", END)
        if clarify:
            g.add_edge("route", "retrieve")
            g.add_edge("route", "clarify_select")
            g.add_edge(["retrieve", "clarify_select"], "ask")
            g.add_edge("ask", "apply")
            g.add_edge("apply", "generate")
        else:
            g.add_edge("retrieve", "generate")
        if verify:
            g.add_edge("generate", "verify_code")
            g.add_edge("verify_code", "verify_llm")
            g.add_edge("verify_llm", "plan")
            g.add_conditional_edges("plan", route_plan, {"generate": "generate", "finalize": "finalize"})
        else:
            g.add_edge("generate", "finalize")
        g.add_edge("finalize", END)
        if not clarify:
            return g.compile()
        from langgraph.checkpoint.memory import InMemorySaver
        return g.compile(checkpointer=InMemorySaver())

    g = StateGraph(LoopState)
    for name, fn in (("scope", n_scope), ("guide", n_guide), ("retrieve", n_retrieve), ("generate", n_generate),
                     ("verify_code", n_verify_code), ("verify_llm", n_verify_llm), ("plan", n_plan),
                     ("finalize", n_finalize)):
        g.add_node(name, fn)
    g.add_edge(START, "scope")
    g.add_conditional_edges("scope", lambda s: "guide" if gate_scope and s["scope"] != "in_scope" else "retrieve",
                            {"guide": "guide", "retrieve": "retrieve"})
    g.add_edge("guide", END)
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "verify_code")
    g.add_edge("verify_code", "verify_llm")
    g.add_edge("verify_llm", "plan")
    g.add_conditional_edges("plan", route_plan, {"generate": "generate", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile()
