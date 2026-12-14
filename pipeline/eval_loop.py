#!/usr/bin/env python3
"""검증 루프 평가 실행 (11-21, graph fill61 + 검증). 재검색 없음.

    python pipeline/eval_loop.py --sets faq --fixed-from v9_s55_graph_fill61_dev --tag v10_s55_loop_dev

--fixed-from: 그 실행의 근거 묶음(context·provided_units)을 그대로 쓴다. 루프 효과를 묶음 차이와 섞지 않기 위해서다
              (질문 임베딩이 호출마다 미세하게 달라 묶음 순서·경계가 바뀐다). 없으면 retrieve(fill=61)로 새로 만든다.
출력(results/v2/, judge.py로 그대로 채점 가능)
    run_<tag>_1st.json   루프의 1차 답변(꼬리 블록 제거 + 층위 표기) = 루프 전
    run_<tag>.json       최종 답변 + loop 필드(scope, 재생성 사유, 검사 결과, 호출 기록)
1차 답변은 꼬리 블록을 요구하는 프롬프트로 새로 생성한다(꼬리 블록 없는 11-17 답변으로는 verify_code를 할 수 없음).
재생성이 없고 partial도 아닌 문항은 최종 = 1차 그대로다.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kg"))

from evaluate_v2 import SYSTEM_GRAPH, USER_TMPL, corpus_unit_ids, load_questions  # noqa: E402
from pipeline.graph import build  # noqa: E402
from pipeline.nodes import CTX_RE, Deps  # noqa: E402
from pipeline.procedure import guide_type  # noqa: E402
from pipeline.prompts import VARIANTS  # noqa: E402

OUT = ROOT / "results" / "v2"
# scope v1 (11-21 개발 42 중 8문항 오판, 폐기). 비교용으로만 남김 — 현행은 pipeline/scope.py
SCOPE_PROMPT = """다음 소비자 상담 질문이 전자상거래·방문판매·전화권유·계속거래(헬스·학원 등 기간 계약)·약관 효력·제품 하자와 품목별 보상 기준에 관한 것이면 in_scope, 의료·보험·임대차·교통사고·임금처럼 판단 대신 담당 기관 안내만 해야 하면 guide_only, 소비자 분쟁이 아니면 out_of_scope입니다.
JSON으로만 답하세요: {{"scope": "in_scope|guide_only|out_of_scope"}}

질문:
{question}"""


def parse_context(context: str) -> list[dict]:
    """'[ID] (역할) 경로\\n본문' 묶음 → [{unit_id, role, text}]"""
    ms = list(CTX_RE.finditer(context))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(context)
        block = context[m.start():end].strip()
        text = block.split("\n", 1)[1].strip() if "\n" in block else ""
        out.append({"unit_id": m.group(1), "role": m.group(2), "text": text})
    return out


def scope_fn(driver=None, override: bool = False):
    """범위 판별 v2(pipeline/scope.py, 11-21): 기본 in_scope 프롬프트 + 라우터가 거래 유형·품목을 냈으면 in_scope로 덮어씀.
    driver가 없으면(테스트) 덮어쓰기 없이 LLM 판정만."""
    from retrieve import CHAT_MODEL, _chat_json, analyze, route_items
    from pipeline.scope import _load, decide_scope, llm_scope
    cache = _load()

    def f(question: str) -> str:
        got = llm_scope(question, _chat_json, CHAT_MODEL, cache)["scope"]
        if driver is None or not override:
            return got
        cats = analyze(driver, question)["categories"]
        items = route_items(driver, question) if "dispute_standard" in cats else []
        return decide_scope(got, cats, items)[0]
    return f


def sonnet_fn(model: str, effort: str):
    import anthropic
    client = anthropic.Anthropic()

    def f(system: str, user: str):
        for attempt in range(4):
            try:
                r = client.messages.create(model=model, max_tokens=16000, system=system,
                                           output_config={"effort": effort},
                                           messages=[{"role": "user", "content": user}])
                break
            except anthropic.APIStatusError as e:  # 과부하·일시 오류만 재시도
                if e.status_code not in (429, 500, 529) or attempt == 3:
                    raise
                time.sleep(20 * (attempt + 1))
        if r.stop_reason in ("max_tokens", "refusal"):
            print(f"  [경고] stop_reason={r.stop_reason}", file=sys.stderr)
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        return text, (r.usage.input_tokens, r.usage.output_tokens)
    return f


def openai_fn(model: str):
    """생성기를 gpt-4o-mini 등 OpenAI 모델로 (evaluate_v2.Chat openai와 같은 설정: temperature 0)."""
    from openai import OpenAI
    base = os.getenv("OPENAI_BASE_URL")
    client = OpenAI(base_url=base) if base else OpenAI()

    def f(system: str, user: str):
        r = client.chat.completions.create(model=model, temperature=0,
                                           messages=[{"role": "system", "content": system},
                                                     {"role": "user", "content": user}])
        u = r.usage
        return (r.choices[0].message.content or "").strip(), (u.prompt_tokens, u.completion_tokens)
    return f


EXC_Q = """UNWIND $ids AS id
MATCH (u:Unit {unit_id: id})
CALL (u) { OPTIONAL MATCH (x:Unit)-[:PROVISO_OF|OVERRIDES]->(u) RETURN collect(DISTINCT x.unit_id) AS a }
CALL (u) { OPTIONAL MATCH (u)-[:SUB_OF]->(:Unit)<-[:PROVISO_OF]-(x:Unit) RETURN collect(DISTINCT x.unit_id) AS b }
RETURN id, a + b AS exc"""  # kg/retrieve.EXPAND의 예외 규칙과 같음


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="faq")
    ap.add_argument("--fixed-from", default="", help="근거 묶음을 가져올 기존 실행 tag (예: v9_s55_graph_fill61_dev)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--gate-scope", action="store_true", help="scope가 in_scope가 아니면 안내로 분기 (데모용, 평가에서는 끔)")
    ap.add_argument("--gen", default="anthropic", choices=["anthropic", "openai"],
                    help="생성기. openai면 OPENAI_GEN_MODEL(기본 gpt-4o-mini), 검증기는 그대로 gpt-4o-mini")
    ap.add_argument("--scope-override", action="store_true", help="라우터 덮어쓰기 켬(11-23 저자 결정으로 기본 끔: 범위 밖 문항을 in_scope로 바꿈)")
    ap.add_argument("--prompt", default="current", choices=["current", "A", "B"],
                    help="생성 프롬프트 변형(pipeline/prompts.py, 11-23 실험 2)")
    ap.add_argument("--no-loop", action="store_true", help="재생성 없음(생성기 1회). 루프 끔 결과는 run_<tag>_1st.json")
    ap.add_argument("--unseal", action="store_true")
    args = ap.parse_args()
    if "final" in args.sets.split(",") and not args.unseal:
        sys.exit("최종 테스트셋은 봉인 중입니다.")
    from build_graph import connect
    from retrieve import _chat_json, analyze, format_pack, retrieve, route_items

    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    corpus = {**corpus, "documents": [d for d in corpus["documents"] if not d.get("handmade")]}
    valid = corpus_unit_ids(corpus)
    qs = load_questions(args.sets.split(","))
    if args.ids:
        qs = [q for q in qs if q["id"] in set(args.ids.split(","))]
    fixed = {}
    if args.fixed_from:
        fixed = {r["id"]: r for r in json.loads((OUT / f"run_{args.fixed_from}.json").read_text(encoding="utf-8"))}
        missing = [q["id"] for q in qs if q["id"] not in fixed]
        if missing:
            sys.exit(f"[중단] 고정 묶음이 없는 문항: {missing}")
    d = connect()
    route_cache = ROOT / "results" / "kg" / "route_cache.jsonl"
    n_route_before = sum(1 for _ in route_cache.open(encoding="utf-8")) if route_cache.exists() else 0

    def get_pack(state: dict):
        q = state["q"]
        if q["id"] in fixed:
            ctx = fixed[q["id"]]["context"]
            return parse_context(ctx), ctx
        text = f"{q.get('background', '')}\n{q['question']}".strip()
        info = analyze(d, text)
        cats = info["categories"]
        items = route_items(d, text) if "dispute_standard" in cats else None
        pack = retrieve(d, text, cats, rewrite=info, by_article=True, items=items, fill=61)
        return [{"unit_id": i.unit_id, "role": i.role, "text": i.text} for i in pack.items], format_pack(pack)

    def exceptions_of(ids: list[str]) -> dict[str, set[str]]:
        if not ids:
            return {}
        recs, _, _ = d.execute_query(EXC_Q, {"ids": ids})
        return {r["id"]: set(r["exc"]) for r in recs}

    if args.gen == "openai":
        model, effort = os.getenv("OPENAI_GEN_MODEL", "gpt-4o-mini"), "-"
        gen = openai_fn(model)
    else:
        model, effort = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"), os.getenv("ANTHROPIC_EFFORT", "high")
        gen = sonnet_fn(model, effort)
    deps = Deps(sonnet=gen, mini_json=_chat_json, get_pack=get_pack, valid_ids=valid,
                exceptions_of=exceptions_of, scope=scope_fn(d, args.scope_override),
                route=lambda text: analyze(d, text)["categories"],
                guide_type=lambda text: guide_type(text, _chat_json), system=SYSTEM_GRAPH + VARIANTS[args.prompt], user_tmpl=USER_TMPL, max_sonnet=1 if args.no_loop else 2,
                sonnet_model=model)
    app = build(deps, gate_scope=args.gate_scope)
    first_runs, final_runs = [], []
    try:
        for q in qs:
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            routed = analyze(d, text)  # 라우팅 캐시 적중 확인용(scope 분리 후에도 analyze v2 결과가 같아야 함)
            s = app.invoke({"qid": q["id"], "question": q["question"], "background": q.get("background", ""), "q": q})
            provided = [p["unit_id"] for p in s["pack"]]
            base = {**q, "condition": "graph_loop", "provided_units": provided, "context": s["context"]}
            n_s = sum(c["kind"] in ("generate", "regenerate") for c in s["calls"])
            tin = sum(c["tokens_in"] for c in s["calls"])
            tout = sum(c["tokens_out"] for c in s["calls"])
            loop = {"scope": s["scope"], "categories": routed["categories"], "regen_reasons": s["regen_reasons"],
                    "final_action": s["final_action"], "final_type": s["final_type"], "tails": s["tails"],
                    "code_checks": s["code_checks"], "llm_checks": s["llm_checks"], "calls": s["calls"],
                    "n_sonnet": n_s, "tokens_in_out": [tin, tout], "answers_raw": s["answers"]}
            first_runs.append({**base, "condition": "graph_loop_1st", "model_answer": s["first_answer"],
                               "tokens_in_out": [s["calls"][0]["tokens_in"], s["calls"][0]["tokens_out"]]})
            final_runs.append({**base, "model_answer": s["final_answer"], "tokens_in_out": [tin, tout], "loop": loop})
            c = s["code_checks"][0]
            llm = s["llm_checks"][0]
            print(f"  {q['id']:10} scope={s['scope']:12} 1차 {s['tails'][0].get('type') or '꼬리X':3} "
                  f"code={int(c['code1'])}{int(c['code2'])}{int(c['code3'])} llm={(llm or {}).get('support', '-'):11} "
                  f"재생성={','.join(s['regen_reasons']) or '-':20} → {s['final_action']} ({s['final_type']}) Sonnet {n_s}")
    finally:
        d.close()
    n_route_after = sum(1 for _ in route_cache.open(encoding="utf-8")) if route_cache.exists() else 0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"run_{args.tag}_1st.json").write_text(json.dumps(first_runs, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / f"run_{args.tag}.json").write_text(json.dumps(final_runs, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {"prompt": args.prompt, "no_loop": args.no_loop, "sets": args.sets, "fixed_from": args.fixed_from, "model": model, "effort": effort, "gate_scope": args.gate_scope,
            "n": len(final_runs), "route_cache_new_lines": n_route_after - n_route_before,
            "scope_counts": {k: sum(r["loop"]["scope"] == k for r in final_runs) for k in ("in_scope", "guide_only", "out_of_scope")}}
    (OUT / f"summary_{args.tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n라우팅 캐시 새 줄 {meta['route_cache_new_lines']} (0이면 analyze v2 전부 캐시 적중), scope {meta['scope_counts']}")
    print(f"저장: run_{args.tag}_1st.json, run_{args.tag}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
