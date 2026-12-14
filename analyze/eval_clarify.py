#!/usr/bin/env python3
"""되묻기 평가 실행 (12-03 뼈대, docs/clarify_v1.md). 개발 세트 전용 — 보류·최종 세트는 받지 않는다(보류 확인은 저자 지시 뒤 따로 연다).

    python analyze/eval_clarify.py --base v15_s55_p1b_s3_dev --packs results/kg/packs_v2eval_s3.json:fill61 --tag v16_clarify_dev [--select-only]

흐름(문항마다, pipeline.graph.build(clarify=True, verify=False) 그대로):
    저장 라우팅 → (저장 묶음 ∥ 고르기) → 질문이 있으면 멈춤 → 응답기(analyze/clarify_responder.py, 평가 전용)가 라벨을 고름 → 재개
    → 거래 유형·업종이 바뀌면 v2 그래프에서 재검색(pipeline.clarify_retrieve.retrieve_clarified) → 생성(스트리밍, 첫 글자 시간 기록).
비교 조건 = --base 실행(같은 프롬프트, 되묻기 없음, 같은 저장 묶음). **질문이 0개인 문항은 --base의 답변을 그대로 복사한다**(다시 생성하지 않음).
--select-only: 고르기와 응답기까지만(생성 없음) — 고르기 모델 비교·질문 수 지표용.
출력: results/v2/run_<tag>.json(evaluate_v2 형식 + clarify 칸, clarify_block = 채점 때 질문 칸에 붙일 확인 문답), results/v2/clarify_log_<tag>.jsonl.
채점: python analyze/rescore_v3.py --set dev --runs <tag> --models B --suffix _v3p3   (clarify_block이 있으면 질문 칸에 붙는다)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kg"))
sys.path.insert(0, str(ROOT / "analyze"))

OUT = ROOT / "results" / "v2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="비교 조건 실행 tag(같은 프롬프트·같은 저장 묶음, 되묻기 없음)")
    ap.add_argument("--packs", required=True, help="저장 묶음 '파일:키' (kg/eval_v2.py 출력, 라우팅·역할 포함)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompt", default="p1b", choices=["p1b", "p1c"])
    ap.add_argument("--select-model", default="", help="고르기 모델(기본: 라우터와 같은 OPENAI_MODEL). claude-…이면 Anthropic")
    ap.add_argument("--select-only", action="store_true")
    ap.add_argument("--items", action="store_true", help="업종 질문(C12)과 업종 자리를 켠다(기본 끔 — 12-03 저자 결정)")
    ap.add_argument("--no-copy", action="store_true", help="질문 0개 문항을 결과에 넣지 않는다(질문이 나간 문항만 반복 생성할 때)")
    ap.add_argument("--ids", default="")
    ap.add_argument("--graph-port", default="7688", help="재검색에 쓰는 그래프(기본 v2 복원 7688)")
    a = ap.parse_args()
    if any(x in a.base + a.tag + a.packs for x in ("final", "heldout")):
        sys.exit("[중단] 이 스크립트는 개발 세트 전용이다")
    os.environ["NEO4J_URI"] = f"bolt://localhost:{a.graph_port}"

    import clarify_responder as RESP
    import retrieve as R
    from build_graph import connect
    from evaluate_v2 import PROMPTS, USER_TMPL
    from grade_v3_code import load_points
    from langgraph.types import Command

    from pipeline import clarify as C
    from pipeline.clarify_retrieve import item_candidates, retrieve_clarified, select_fn
    from pipeline.graph import build
    from pipeline.nodes import Deps
    from rag import calllog
    from rag.stream import stream_sonnet

    catalog = C.load_catalog()
    if not catalog:
        sys.exit(f"[중단] 검수된 카탈로그가 없다({C.CATALOG.name}의 '저자 판정' y 항목 0개)")
    driver = connect()
    valid = {r["id"] for r in driver.execute_query("MATCH (u:Unit) RETURN u.unit_id AS id")[0]}
    cat_ids = {r["id"] for r in driver.execute_query("MATCH (c:Category) RETURN c.category_id AS id")[0]}
    err = C.validate(catalog, valid, cat_ids)
    if err:
        sys.exit("[중단] 카탈로그 형식 오류\n  " + "\n  ".join(err))
    base = {r["id"]: r for r in json.loads((OUT / f"run_{a.base}.json").read_text(encoding="utf-8"))}
    path, key = a.packs.rsplit(":", 1)
    stored = json.loads(Path(path).read_text(encoding="utf-8"))["packs"]
    _, Q = load_points("dev")
    want = set(filter(None, a.ids.split(",")))
    ids = [i for i in sorted(base) if not want or i in want]
    if any(base[i]["provided_units"] != stored[i][key] for i in ids):
        sys.exit("[중단] --base 실행의 묶음이 --packs와 다르다")

    cur: dict = {}

    def get_pack(s: dict):
        if s.get("route_override") is None and not s.get("clarify_item"):  # 1차: 저장 묶음 그대로
            b = base[s["qid"]]
            return [{"unit_id": u, "role": "", "text": ""} for u in b["provided_units"]], b["context"]
        text = f"{s.get('background', '')}\n{s['question']}".strip()
        info = R.analyze(driver, text)  # 캐시된 재작성 결과(질의어) — 거래 유형만 응답대로 바꾼다
        cats = s["route_override"]
        items = stored[s["qid"]].get("items") or None
        pack = retrieve_clarified(driver, text, cats, info, items=items, picked_item=s.get("clarify_item") or "")
        return [{"unit_id": i.unit_id, "role": i.role, "text": i.text} for i in pack.items], R.format_pack(pack)

    def sonnet(system: str, user: str):
        text, usage, ttft = stream_sonnet(system, user, stage="generate(clarify)")
        cur["ttft"] = ttft
        return text, usage

    deps = Deps(sonnet=sonnet, mini_json=lambda p: {}, get_pack=get_pack, valid_ids=valid, exceptions_of=lambda k: {},
                route=lambda text: stored[cur["qid"]]["route"], system=PROMPTS[a.prompt], user_tmpl=USER_TMPL,
                extra={"clarify_select": select_fn(catalog, a.select_model or None), "item_candidates": lambda text: item_candidates(driver, text),
                       "route_items": lambda text: stored[cur["qid"]].get("items") or [], "clarify_items": a.items})
    app = build(deps, clarify=True, verify=False, catalog=catalog)
    runs, logf = [], (OUT / f"clarify_log_{a.tag}.jsonl").open("w", encoding="utf-8")
    try:
        for i in ids:
            b = base[i]
            cur.clear()
            cur["qid"] = i
            calllog.set_qid(i)
            cfg = {"configurable": {"thread_id": f"{a.tag}:{i}"}}
            t0 = time.time()
            # 생성 전에 멈추게 하려면 질문이 없을 때도 ask 뒤에서 끊어야 한다 → interrupt_before로 apply 앞에서 한 번 멈춘다
            s = app.invoke({"qid": i, "question": b["question"], "background": b.get("background", "")}, cfg, interrupt_before=["apply"])
            t_shown = time.time() - t0
            asked = s["__interrupt__"][0].value["questions"] if s.get("__interrupt__") else []
            rec = {"qid": i, "route": stored[i]["route"], "questions": asked, "dropped": app.get_state(cfg).values.get("clarify_dropped", []),
                   "seconds_to_questions": round(t_shown, 2), "gold_type": Q[i]["정답 결론 유형"],
                   "timings": app.get_state(cfg).values.get("timings", {})}
            if a.select_only:  # 고르기까지만: 응답기·생성 없음
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"  {i} 질문 {len(asked)} {[q['id'] for q in asked]} | 버림 {[(d['id'], d['why'][:8]) for d in rec['dropped'] if d['why'] != '필요 없음']}", flush=True)
                continue
            if not asked and a.no_copy:
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            if not asked:  # 질문 0개: 비교 조건의 답변을 그대로 복사(입력이 글자까지 같다)
                runs.append({**b, "clarify": {"n_questions": 0}, "clarify_block": "", "copied_from": a.base})
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"  {i} 질문 0 → 복사", flush=True)
                continue
            ref = f"{b.get('answer', '')}"
            answers, rlog = RESP.respond(f"{b.get('background', '')}\n{b['question']}".strip(), asked, ref, Q[i].get("조건 목록", ""), qid=i)
            rec.update({"answers": answers, "responder": rlog, "responder_model": RESP.MODEL})
            t1 = time.time()
            s = app.invoke(Command(resume=answers), cfg)
            rec.update({"confirmed": s.get("confirmed_facts", []), "unknown": s.get("unknown_facts", []), "rerouted": s.get("rerouted"),
                        "timings": s.get("timings", {}), "ttft_after_answer": round(cur.get("ttft") or 0, 2) + round(s.get("timings", {}).get("apply_retrieve", 0), 2),
                        "seconds_after_answer": round(time.time() - t1, 2)})
            runs.append({**{k: v for k, v in b.items() if k not in ("model_answer", "tokens_in_out", "context", "provided_units")},
                         "provided_units": [p["unit_id"] for p in s["pack"]], "context": s["context"], "model_answer": s["final_answer"],
                         "tokens_in_out": [s["calls"][-1]["tokens_in"], s["calls"][-1]["tokens_out"]],
                         "clarify": {"n_questions": len(asked), **{k: rec[k] for k in ("questions", "answers", "confirmed", "unknown", "rerouted", "timings")}},
                         "clarify_block": s.get("fact_block", "")})
            logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"  {i} 질문 {len(asked)} {[q['id'] for q in asked]} → {list(answers.values())}" + (f" | 재라우팅 {s['rerouted']}" if s.get("rerouted") else ""), flush=True)
    finally:
        logf.close()
        driver.close()
    if a.select_only:
        import statistics
        from collections import Counter
        recs = [json.loads(l) for l in (OUT / f"clarify_log_{a.tag}.jsonl").open(encoding="utf-8")]
        n = [len(r["questions"]) for r in recs]
        conf = [len(r["questions"]) for r in recs if r["gold_type"] == "확정"]
        why = Counter(d["why"].split("(")[0] for r in recs for d in r["dropped"])
        c12 = [r["qid"] for r in recs if any(q["kind"] == "items" for q in r["questions"])]
        asked = Counter(q["id"] for r in recs for q in r["questions"])
        tm = lambda k: [r["timings"][k] for r in recs if r["timings"].get(k)]
        med = lambda v: f"{statistics.median(v):.2f}" if v else "-"
        print(f"\n[{a.tag}] 고르기 모델 {a.select_model or R.CHAT_MODEL} | 문항 {len(recs)}")
        print(f"  질문 수 분포 {dict(sorted(Counter(n).items()))} · 평균 {sum(n) / len(n):.2f} | 정답 확정 {len(conf)}문항 평균 {sum(conf) / len(conf):.2f} (업종 질문 빼면 "
              f"{sum(len([q for q in r['questions'] if q['kind'] != 'items']) for r in recs if r['gold_type'] == '확정') / len(conf):.2f})")
        print(f"  낸 질문 {dict(asked.most_common())}")
        print(f"  버린 사유 {dict(why)} | stated로 걸러진 수 {why['질문에 이미 있음']} · 지어낸 구절 {why['지어낸 구절']}")
        print(f"  업종 질문(C12) 발동 {len(c12)}문항 | 업종 후보 수 분포 {dict(sorted(Counter(r['timings'].get('n_item_candidates', 0) for r in recs).items()))}")
        print(f"  시간(초, 중앙값): 고르기 호출 {med(tm('select_model'))} (최대 {max(tm('select_model'), default=0):.2f}) · 업종 후보 호출 {med(tm('item_candidates'))} · 확인 단계 전체 {med(tm('select'))}")
    if not a.select_only:
        (OUT / f"run_{a.tag}.json").write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
        (OUT / f"summary_{a.tag}.json").write_text(json.dumps({"config": {"tag": a.tag, "base": a.base, "packs_from": a.packs, "prompt": a.prompt + "+fact_rules",
                                                                           "corpus": "data/legal_corpus_v2.json", "clarify": True, "select_model": a.select_model or R.CHAT_MODEL,
                                                                           "responder_model": RESP.MODEL, "n_questions": len(runs)}}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
