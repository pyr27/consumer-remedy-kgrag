"""Chainlit 최소 화면 (11-21). 같은 프로세스에서 LangGraph(pipeline/graph.py)를 부른다. 별도 FastAPI 층 없음.

    chainlit run app/app.py        (Neo4j가 떠 있어야 함, OPENAI_API_KEY·ANTHROPIC_API_KEY 필요)

흐름: scope v2(범위 밖이면 유형별 기관 안내) → analyze v2 라우팅·품목 → retrieve(fill61) → Sonnet 스트리밍(꼬리 블록은 화면에 안 보임)
→ verify_code·verify_llm → (필요하면 재생성 1회, 다시 스트리밍) → 층위 3종 + 절차 3단 + 법률자문 아님 고지. 인용 조항 ID는 눌러서 원문을 연다.
되묻기는 기본 끔. CLARIFY=1이면 확인 질문(docs/clarify_v1.md)을 버튼으로 묻는다 — 검수된 카탈로그(data/clarify_catalog.csv)가 있어야 질문이 나온다.
  되묻기 경로의 검색 기준은 v2 복원 그래프다(NEO4J_URI=bolt://localhost:7688로 띄운다). 끄면 11-23 고정 경로(v1) 그대로.
범위 판별의 라우터 덮어쓰기는 저자 결정 전까지 끔(SCOPE_OVERRIDE=1로 켬).
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import chainlit as cl

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]

from app.display import WELCOME, cited_ids, compose, visible_prefix  # noqa: E402
from evaluate_v2 import SYSTEM_GRAPH, USER_TMPL, corpus_unit_ids  # noqa: E402
from pipeline.graph import build  # noqa: E402
from pipeline.nodes import Deps  # noqa: E402
from pipeline.procedure import guide_type  # noqa: E402
from pipeline.scope import decide_scope, llm_scope  # noqa: E402

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
EFFORT = os.getenv("ANTHROPIC_EFFORT", "high")
SCOPE_OVERRIDE = os.getenv("SCOPE_OVERRIDE", "0") == "1"
CLARIFY = os.getenv("CLARIFY", "0") == "1"


@lru_cache(maxsize=1)
def resources():
    import anthropic
    from build_graph import connect
    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    corpus = {**corpus, "documents": [d for d in corpus["documents"] if not d.get("handmade")]}
    units = {}
    for d in corpus["documents"]:
        head = f"{d.get('law', '')} {d.get('title', '')}".strip()
        for u in d.get("units", []):
            units[u["unit_id"]] = (u.get("label") or head, u.get("text", ""))
    return {"driver": connect(), "client": anthropic.Anthropic(), "valid": corpus_unit_ids(corpus), "units": units}


def run_pipeline(question: str, msg: cl.Message) -> dict:
    """작업 스레드에서 실행. 스트리밍 토큰은 cl.run_sync로 화면에 보낸다."""
    from pipeline.eval_loop import EXC_Q
    from retrieve import CHAT_MODEL, _chat_json, analyze, format_pack, retrieve, route_items
    R = resources()
    d, client = R["driver"], R["client"]
    paths: dict[str, str] = {}
    routed: dict[str, dict] = {}

    def route_info(text: str) -> dict:
        if text not in routed:
            info = analyze(d, text)
            items = route_items(d, text) if "dispute_standard" in info["categories"] else []
            routed[text] = {**info, "items": items}
        return routed[text]

    def scope(text: str) -> str:
        got = llm_scope(text, _chat_json, CHAT_MODEL)["scope"]
        if not SCOPE_OVERRIDE:
            return got
        r = route_info(text)
        return decide_scope(got, r["categories"], r["items"])[0]

    def get_pack(state: dict):
        r = route_info(state["question"])
        if state.get("route_override") is not None or state.get("clarify_item"):  # 되묻기 응답 반영 뒤의 재검색
            from pipeline.clarify_retrieve import retrieve_clarified
            pack = retrieve_clarified(d, state["question"], state.get("route_override") or r["categories"], r, items=r["items"] or None,
                                      picked_item=state.get("clarify_item") or "")
        else:
            pack = retrieve(d, state["question"], r["categories"], rewrite=r, by_article=True, items=r["items"] or None, fill=61)
        for i in pack.items:
            paths[i.unit_id] = i.path
        return [{"unit_id": i.unit_id, "role": i.role, "text": i.text} for i in pack.items], format_pack(pack)

    def exceptions_of(ids):
        if not ids:
            return {}
        recs, _, _ = d.execute_query(EXC_Q, {"ids": ids})
        return {x["id"]: set(x["exc"]) for x in recs}

    n_calls = {"n": 0}

    def sonnet(system: str, user: str):
        n_calls["n"] += 1
        if n_calls["n"] > 1:  # 재생성: 화면을 비우고 다시 스트리밍
            msg.content = "_검증 결과 근거로 확인되지 않은 판단이 있어 다시 작성하고 있습니다…_\n\n"
            cl.run_sync(msg.update())
        prefix = msg.content if n_calls["n"] > 1 else ""
        text, shown = "", 0
        import time
        t_gen, t_first = time.time(), None
        with client.messages.stream(model=MODEL, max_tokens=16000, system=system, output_config={"effort": EFFORT},
                                    messages=[{"role": "user", "content": user}]) as stream:
            for delta in stream.text_stream:
                text += delta
                vis = visible_prefix(text)
                if len(vis) > shown:
                    t_first = t_first or time.time()
                    cl.run_sync(msg.stream_token(vis[shown:]))
                    shown = len(vis)
            final = stream.get_final_message()
        try:
            from rag import calllog
            calllog.log(stage="generate(stream)", provider="anthropic", model=MODEL, tin=final.usage.input_tokens, tout=final.usage.output_tokens, seconds=time.time() - t_gen, ttft=(t_first - t_gen) if t_first else None)
        except Exception:
            pass
        if prefix:
            msg.content = prefix + visible_prefix(text, done=True)
        return text, (final.usage.input_tokens, final.usage.output_tokens)

    deps = Deps(sonnet=sonnet, mini_json=_chat_json, get_pack=get_pack, valid_ids=R["valid"], exceptions_of=exceptions_of,
                scope=scope, route=lambda text: route_info(text)["categories"],
                guide_type=lambda text: guide_type(text, _chat_json), system=SYSTEM_GRAPH, user_tmpl=USER_TMPL, sonnet_model=MODEL)
    if not CLARIFY:
        s = build(deps, gate_scope=True).invoke({"question": question, "background": ""})
        s["paths"] = paths
        return s
    # 되묻기: 질문이 있으면 그래프가 ask 노드에서 멈춘다. on_message가 버튼으로 묻고 s["_resume"](응답)으로 이어 간다
    import uuid

    from langgraph.types import Command

    from pipeline import clarify as C
    from pipeline.clarify_retrieve import item_candidates, select_fn
    catalog = C.load_catalog()
    deps.extra.update({"clarify_select": select_fn(catalog), "item_candidates": lambda text: item_candidates(d, text),
                       "route_items": lambda text: route_info(text)["items"], "clarify_items": os.getenv("CLARIFY_ITEMS", "0") == "1"})
    graph = build(deps, gate_scope=True, clarify=True, catalog=catalog)
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    s = graph.invoke({"question": question, "background": ""}, cfg)
    s["paths"] = paths

    def resume(answers: dict) -> dict:
        out = graph.invoke(Command(resume=answers), cfg)
        out["paths"] = paths
        return out
    s["_resume"] = resume
    return s


STARTERS = [  # 데모 예시(평가 문항과 겹치지 않게 새로 만든 질문, data/demo/demo_questions.jsonl)
    ("이어폰 단순 변심 반품", "온라인 쇼핑몰에서 블루투스 이어폰을 샀는데 포장 비닐만 뜯고 사용은 안 했어요. 받은 지 5일 됐는데 단순 변심으로 반품할 수 있나요?"),
    ("필라테스 중도 해지 환불", "필라테스 30회권을 120만 원에 결제하고 8회 다녔는데 이사 때문에 그만두려고 합니다. 센터가 할인 전 1회 가격으로 계산해서 돌려줄 돈이 거의 없다는데 맞나요?"),
    ("세탁기 반복 고장", "산 지 8개월 된 세탁기가 탈수할 때마다 멈춰요. 같은 고장으로 벌써 세 번째 수리를 받았는데 교환이나 환불을 요구할 수 있나요?"),
    ("보험 계약 해지(범위 밖)", "어머니가 암 진단비를 청구했더니 보험사가 가입할 때 병력을 알리지 않았다며 계약을 해지하겠다고 합니다. 어떻게 대응해야 하나요?"),
]
ERROR_TEXT = ("죄송합니다. 답변을 만드는 중에 문제가 생겼습니다({kind}). 잠시 뒤 다시 질문해 주십시오. "
              "급한 경우 1372 소비자상담센터에 문의하십시오.")


@cl.set_chat_profiles
async def chat_profiles(user=None, language=None):
    """첫 화면(welcome screen)은 메시지가 하나라도 있으면 사라지고 예시 질문 버튼도 함께 숨는다(Chainlit 2.12 프론트엔드).
    그래서 안내 문구·고지는 시작 메시지가 아니라 채팅 프로필 설명(아이콘이 있어야 첫 화면에 표시됨)으로 띄운다."""
    return [cl.ChatProfile(name="상담", markdown_description=WELCOME, icon="/public/icon.svg", default=True,
                           starters=[cl.Starter(label=label, message=msg) for label, msg in STARTERS])]


@cl.on_message
async def on_message(message: cl.Message):
    msg = cl.Message(content="")
    await msg.send()
    try:
        s = await cl.make_async(run_pipeline)(message.content, msg)
    except Exception as e:  # Neo4j 꺼짐·API 오류 등: 사용자에게는 일반 안내, 자세한 내용은 서버 로그
        import logging
        logging.exception("pipeline error")
        kind = "검색 데이터베이스 연결" if "ServiceUnavailable" in type(e).__name__ or "neo4j" in type(e).__module__ else "모델 호출 또는 처리"
        msg.content = ERROR_TEXT.format(kind=kind)
        await msg.update()
        return
    if s.get("__interrupt__"):  # 확인 질문: 선택지를 버튼으로. 시간 안에 고르지 않으면 "모르겠어요"로 본다
        from pipeline.clarify import UNKNOWN
        answers = {}
        for q in s["__interrupt__"][0].value["questions"]:
            res = await cl.AskActionMessage(content=q["question"], timeout=180,
                                            actions=[cl.Action(name="clarify", payload={"label": c}, label=c) for c in q["choices"]]).send()
            answers[q["id"]] = (res or {}).get("payload", {}).get("label", UNKNOWN)
        try:
            s = await cl.make_async(s["_resume"])(answers)
        except Exception:
            import logging
            logging.exception("pipeline error (resume)")
            msg.content = ERROR_TEXT.format(kind="모델 호출 또는 처리")
            await msg.update()
            return
    content = compose(s["final_answer"], s.get("procedure", ""))
    units = resources()["units"]
    elements = []
    for uid in cited_ids(content):
        label, text = units.get(uid, ("", "(코퍼스에 없는 ID)"))
        path = s["paths"].get(uid) or label
        elements.append(cl.Text(name=uid, content=f"**{uid}**  {path}\n\n{text}", display="side"))
    msg.content = content
    msg.elements = elements
    await msg.update()
