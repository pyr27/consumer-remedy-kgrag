#!/usr/bin/env python3
"""판정 후보 C1·C2(Anthropic)를 Message Batches로 돌리는 채점 경로 (12-04 저자 지시: 채점 모델을 Anthropic으로 옮길 수 있는지 검증).

    python analyze/judge_batch_anthropic.py --model C2 --runs <tag>[,<tag>] [--ids a,b] [--suffix _v3p3]   # 저장 답변 재채점
    python analyze/judge_batch_anthropic.py --model C2 --variants                                          # 변형 시험(개발)
    python analyze/judge_batch_anthropic.py --model C2 --runs ... --resume <batch id>                      # 끊긴 묶음 이어받기

같은 것: 모델·추론 설정·프롬프트(v3p3)·요청 본문(grade_v3.anthropic_params)·출력 해석(grade_v3.anthropic_parse)·근거 문장 재시도 규칙.
다른 것: 호출 방식(묶어서 비동기), 단가(표준의 50% — pricing.yaml의 <모델>-batch), 캐시 파일(results/v2/grade_v3_cache_anthropic_batch.jsonl).
방법은 rescore_v3_batch.py와 같다: grade_v3.ask를 '캐시에 없으면 모아 두는' 함수로 바꿔 끼우고 채점 로직을 돌린다 → 모인 요청을 한 묶음으로 보낸다
  → 결과를 캐시에 넣고 다시 돌린다(근거 문장 재시도 때문에 최대 4회전). 다 모이면 rescore_v3 / test_grader_v3를 그 캐시로 돌려 같은 형식의 결과를 만든다.
개발 세트만. 채점은 한 번에 하나만 실행한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "analyze")]
import grade_v3 as G  # noqa: E402
from grade_v3_code import load_points  # noqa: E402
from rescore_v3_batch import _names  # noqa: E402

OUT = ROOT / "results" / "v2"
STATE = OUT / "anthropic_batch_state.json"


class Pending(Exception):
    pass


def run_batch(which: str, reqs: dict[str, tuple[str, str]], resume: str = "") -> dict:
    """reqs = {키: (prefix, suffix)} → {키: {data, usage} | {error}}. 묶음 ID는 상태 파일에 남긴다(끊기면 --resume)."""
    import anthropic
    cl = anthropic.Anthropic(max_retries=6)
    if resume:
        bid = resume
    else:
        b = cl.messages.batches.create(requests=[{"custom_id": k, "params": G.anthropic_params(which, p, s)} for k, (p, s) in reqs.items()])
        bid = b.id
        STATE.write_text(json.dumps({"batch_id": bid, "model": which, "n": len(reqs), "at": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    print(f"  묶음 {bid}", flush=True)
    while True:
        b = cl.messages.batches.retrieve(bid)
        if b.processing_status == "ended":
            break
        time.sleep(30)
    out = {}
    for e in cl.messages.batches.results(bid):
        if e.result.type != "succeeded":
            out[e.custom_id] = {"error": e.result.type}
            continue
        data, usage = G.anthropic_parse(which, e.result.message)
        usage["model"] = G.MODELS[which] + "-batch"
        usage["seconds"] = 0.0
        out[e.custom_id] = {"data": data, "usage": usage}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(G.ANTHROPIC_CFG))
    ap.add_argument("--runs", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--suffix", default="_v3p3")
    ap.add_argument("--resume", default="")
    ap.add_argument("--set", default="dev", choices=["dev", "heldout", "final", "cases"], help="heldout = 보류 28(저자 지시가 있을 때만), final = 최종 48(요점표 고정 뒤), cases = 새 세트(12-05, 요점표 고정 뒤)")
    a = ap.parse_args()
    which = a.model
    bm = G.MODELS[which] + "-batch"
    if bm not in G.PRICING:
        sys.exit(f"[중단] pricing.yaml에 {bm} 단가가 없다")
    G.CACHE = OUT / "grade_v3_cache_anthropic_batch.jsonl"
    G._cache = None
    G._load_cache()
    pending: dict[str, tuple[str, str]] = {}

    def ask(w: str, prefix: str, suffix: str, run: int, extra_key: str = "") -> dict:  # grade_v3.ask와 같은 키
        key = hashlib.sha1(f"{G.PROMPT_VERSION}|{G.MODELS[w]}|{G.CFG_NAME[w]}|run{run}|{extra_key}|{prefix}{suffix}".encode()).hexdigest()
        c = G._load_cache()
        if key in c:
            return {**c[key], "cached_hit": True}
        pending[key] = (prefix, suffix)
        raise Pending()

    def no_realtime(*_a, **_k):
        raise RuntimeError("batch 경로에서 실시간 호출이 일어남(캐시 누락)")
    G.ask = ask
    G._anthropic_json = no_realtime

    import rescore_v3 as RS
    import test_grader_v3 as TG
    P, Q = load_points(a.set)
    jobs = []  # (질문, 답변, 문항 id, 조항 대응표)
    want = set(filter(None, a.ids.split(",")))
    tags = [t for t in a.runs.split(",") if t]
    for t in tags:
        for r in RS.load_run(t):
            if r["id"] in Q and (not want or r["id"] in want):
                q = f"{r.get('background', '')} {r['question']}".strip()
                if r.get("clarify_block"):
                    q += "\n\n" + r["clarify_block"]
                jobs.append((q, r["model_answer"], r["id"], _names(t)))
    if a.variants:
        qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "v2" / TG.SETS["dev"]).open(encoding="utf-8") if l.strip()}
        names = TG.unit_names()
        for v in (json.loads(l) for l in (OUT / "variants_dev.jsonl").open(encoding="utf-8") if l.strip()):
            if v["status"] == "ok":
                q = qs[v["qid"]]
                jobs.append((f"{q.get('background', '')} {q['question']}".strip(), v["variant"], v["qid"], names))
    spent, t_all, n_req = [], time.time(), 0
    from rag import calllog
    for rnd in range(1, 5):
        pending.clear()
        for q, ans, qid, names in jobs:
            pts, qrow = P[qid], Q[qid]
            ids = G.members(qrow["명시 근거"]) + G.members(qrow["필요 근거"]) + G.re.findall(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]", ans)
            prefix = G.PREFIX.format(question=q, answer=ans, table=G.unit_table(names, ids[:60]))  # grade_answer와 같은 식
            fns = [lambda p=p: G.judge_point(which, prefix, ans, p, 1) for p in pts if p["상태"] == "채점"]
            fns += [lambda: G.judge_excess(which, q, ans, pts, qrow, 1), lambda: G.judge_type(which, q, ans, 1)]
            for fn in fns:
                try:
                    fn()
                except Pending:
                    pass
        if not pending:
            break
        print(f"[{rnd}회전] 요청 {len(pending)}개 제출", flush=True)
        t0 = time.time()
        got = run_batch(which, dict(pending), a.resume if rnd == 1 else "")
        c = G._load_cache()
        errs = 0
        with G.CACHE.open("a", encoding="utf-8") as f:
            for k, v in got.items():
                if "error" in v:
                    errs += 1
                    continue
                c[k] = v
                f.write(json.dumps({"key": k, "value": v}, ensure_ascii=False) + "\n")
                u = v["usage"]
                spent.append(u)
                calllog.log(stage="judge_batch", provider="anthropic", model=bm, tin=u["in"], cached=u["cached"], tout=u["out"], thinking=0, seconds=0, cache_write=u["cache_write"])
        n_req += len(got)
        print(f"[{rnd}회전] 완료 {len(got) - errs}/{len(got)} (오류 {errs}), {time.time() - t0:.0f}초", flush=True)
        if errs == len(got):
            sys.exit("[중단] 묶음 전체 실패")
    else:
        if pending:
            print(f"[주의] 4회전 뒤에도 남은 요청 {len(pending)}개")
    cost = sum(G.cost_of(u) for u in spent)
    if spent:
        print(f"Batch 합계: 요청 {n_req}개, 벽시계 {time.time() - t_all:.0f}초, 비용 ${cost:.3f} | 입력 {sum(u['in'] for u in spent):,} (캐시 읽기 {sum(u['cached'] for u in spent):,} · 쓰기 {sum(u['cache_write'] for u in spent):,})"
              f" 출력 {sum(u['out'] for u in spent):,} | 호출당 ${cost / len(spent):.4f}")

    def ask_cached(w, prefix, suffix, run, extra_key=""):
        try:
            return ask(w, prefix, suffix, run, extra_key)
        except Pending:
            raise RuntimeError("캐시 누락")
    G.ask = ask_cached
    if tags:
        sys.argv = ["rescore_v3.py", "--set", a.set, "--runs", a.runs, "--models", which, "--suffix", a.suffix] + (["--ids", a.ids] if a.ids else [])
        RS.main()
    if a.variants:
        sys.argv = ["test_grader_v3.py", "--set", "dev", "--models", which]
        TG.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
