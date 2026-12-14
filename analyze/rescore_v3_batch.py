#!/usr/bin/env python3
"""판정 B를 Gemini Batch로 돌리는 채점 경로 (12-04 저자 지시). 실시간 경로(rescore_v3.py)는 그대로 둔다.

    python analyze/rescore_v3_batch.py --set dev --runs <tag>[,<tag>] [--ids a,b] [--suffix _v3p3_batch] [--compare-suffix _v3p3]

같은 것: 모델(gemini-4-hydrogen), thinking_level, 프롬프트(v3p3 — grade_v3의 PREFIX·SUFFIX·EXCESS·TYPE을 그 함수 그대로 써서 만든다), 요청 본문, 출력 해석·검증 규칙.
다른 것: 호출 방식(묶어서 비동기), 단가(표준의 50%), 캐시 파일(results/v2/grade_v3_cache_batch.jsonl — 실시간 캐시와 섞지 않는다).
방법: grade_v3.ask를 '캐시에 없으면 모아 두는' 함수로 바꿔 끼우고 채점 로직을 그대로 돌린다 → 모인 요청을 한 묶음으로 보낸다 → 결과를 캐시에 넣고 다시 돌린다.
  요점 판정의 근거 문장 재시도(답변에 없는 문장을 든 경우, 최대 2회)는 앞 회차 결과를 봐야 만들 수 있으므로 회차를 나눠 보낸다(최대 4회전).
  모두 캐시에 들어오면 rescore_v3.main을 그 캐시로 돌려 같은 형식의 판정본(grade_v3_<run>_B<suffix>.json)을 만든다(실시간 호출은 막아 둔다).
--compare-suffix: 같은 실행의 실시간 판정본과 요점 판정을 비교한다(검증용).
개발·보류 세트만(rescore_v3와 같은 제한). 채점은 한 번에 하나만 실행한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "analyze")]
import grade_v3 as G  # noqa: E402
from gemini_batch import run_batch  # noqa: E402
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
BATCH_MODEL = "gemini-4-hydrogen-batch"


class Pending(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["dev", "heldout", "final", "cases"])  # final·cases: 12-12 저자 지시(논문 주 수치를 B로)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--suffix", default="_v3p3_batch")
    ap.add_argument("--compare-suffix", default="")
    a = ap.parse_args()
    if BATCH_MODEL not in G.PRICING:
        sys.exit(f"[중단] pricing.yaml에 {BATCH_MODEL} 단가가 없다")
    G.CACHE = OUT / "grade_v3_cache_batch.jsonl"
    G._cache = None
    pending: dict[str, str] = {}

    def ask(which: str, prefix: str, suffix: str, run: int, extra_key: str = "") -> dict:  # grade_v3.ask와 같은 키
        model = G.MODELS[which]
        cfg = f"t0|{G.GEMINI_THINKING}"
        key = hashlib.sha1(f"{G.PROMPT_VERSION}|{model}|{cfg}|run{run}|{extra_key}|{prefix}{suffix}".encode()).hexdigest()
        c = G._load_cache()
        if key in c:
            return {**c[key], "cached_hit": True}
        pending[key] = prefix + suffix
        raise Pending()

    def no_realtime(*_a, **_k):
        raise RuntimeError("batch 경로에서 실시간 호출이 일어남(캐시 누락)")
    G.ask = ask
    G._gemini_json = no_realtime

    import rescore_v3 as RS
    P, Q = load_points(a.set)
    want = set(filter(None, a.ids.split(",")))
    tags = a.runs.split(",")
    rows = {t: [r for r in RS.load_run(t) if r["id"] in Q and (not want or r["id"] in want)] for t in tags}
    spent, t_all, n_req = [], time.time(), 0
    from rag import calllog
    for rnd in range(1, 5):
        pending.clear()
        for t in tags:
            names, _ = (None, None)
            corpus_names = _names(t)
            for r in rows[t]:
                q = f"{r.get('background', '')} {r['question']}".strip()
                if r.get("clarify_block"):
                    q += "\n\n" + r["clarify_block"]
                pts, qrow = P[r["id"]], Q[r["id"]]
                live = [p for p in pts if p["상태"] == "채점"]
                ids = G.members(qrow["명시 근거"]) + G.members(qrow["필요 근거"]) + G.re.findall(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]", r["model_answer"])
                prefix = G.PREFIX.format(question=q, answer=r["model_answer"], table=G.unit_table(corpus_names, ids[:60]))  # grade_answer와 같은 식
                for p in live:
                    try:
                        G.judge_point("B", prefix, r["model_answer"], p, 1)
                    except Pending:
                        pass
                for fn in (lambda: G.judge_excess("B", q, r["model_answer"], pts, qrow, 1), lambda: G.judge_type("B", q, r["model_answer"], 1)):
                    try:
                        fn()
                    except Pending:
                        pass
        if not pending:
            break
        print(f"[{rnd}회전] 요청 {len(pending)}개 제출", flush=True)
        t0 = time.time()
        got = run_batch(G.MODELS["B"], list(pending.items()), thinking_level=G.GEMINI_THINKING, name=f"grade_v3_r{rnd}")
        c = G._load_cache()
        errs = 0
        with G.CACHE.open("a", encoding="utf-8") as f:
            for k, v in got.items():
                if "error" in v:
                    errs += 1
                    continue
                v["usage"]["seconds"] = 0.0
                c[k] = v
                f.write(json.dumps({"key": k, "value": v}, ensure_ascii=False) + "\n")
                spent.append(v["usage"])
                calllog.log(stage="judge_batch", provider="google", model=BATCH_MODEL, tin=v["usage"]["in"], cached=v["usage"]["cached"], tout=v["usage"]["out"], thinking=v["usage"]["thinking"], seconds=0)
        n_req += len(got)
        print(f"[{rnd}회전] 완료 {len(got) - errs}/{len(got)} (오류 {errs}), {time.time() - t0:.0f}초", flush=True)
    else:
        if pending:
            sys.exit(f"[중단] 4회전 뒤에도 남은 요청 {len(pending)}개")
    cost = sum(G.cost_of(u) for u in spent)
    std = sum(G.cost_of({**u, "model": G.MODELS["B"]}) for u in spent)
    print(f"Batch 합계: 요청 {n_req}개, 벽시계 {time.time() - t_all:.0f}초, 비용 ${cost:.3f} (같은 토큰을 표준 단가로 내면 ${std:.3f})")

    # 같은 형식의 판정본을 만든다(전부 캐시 적중 — 실시간 호출은 막혀 있다). rescore_v3.main은 G.ask를 통해 캐시만 읽는다
    def ask_cached(which, prefix, suffix, run, extra_key=""):
        try:
            return ask(which, prefix, suffix, run, extra_key)
        except Pending:
            raise RuntimeError("캐시 누락")
    G.ask = ask_cached
    sys.argv = ["rescore_v3.py", "--set", a.set, "--runs", a.runs, "--models", "B", "--suffix", a.suffix] + (["--ids", a.ids] if a.ids else [])
    RS.main()

    if a.compare_suffix:
        for t in tags:
            A_ = json.loads((OUT / f"grade_v3_{t}_B{a.compare_suffix}.json").read_text(encoding="utf-8"))["items"]
            B_ = json.loads((OUT / f"grade_v3_{t}_B{a.suffix}.json").read_text(encoding="utf-8"))["items"]
            pairs = [(A_[i]["final"]["points"][p]["verdict"], B_[i]["final"]["points"][p]["verdict"], p) for i in B_ if i in A_ and "final" in B_[i] for p in B_[i]["final"]["points"]]
            same = sum(x == y for x, y, _ in pairs)
            two = sum((x == "일치") == (y == "일치") for x, y, _ in pairs)
            print(f"\n[{t}] 실시간 대 Batch — 문항 {len(B_)}, 요점 {len(pairs)}: 판정 4범주 일치 {same}/{len(pairs)} ({same / max(1, len(pairs)):.0%}), 일치/그 외 2범주 일치 {two}/{len(pairs)}")
            print("  갈린 요점(실시간 → Batch): " + (", ".join(f"{p} {x}→{y}" for x, y, p in pairs if x != y) or "없음"))
            print("  혼동(실시간, Batch): " + str(dict(Counter((x, y) for x, y, _ in pairs))))
            ty = [(A_[i]["final"].get("answer_type"), B_[i]["final"].get("answer_type")) for i in B_ if i in A_]
            print(f"  결론 유형 같음 {sum(x == y for x, y in ty)}/{len(ty)} · 요약 지표(유형 뺀 내용) 같음 {sum(A_[i]['summary']['correct_content_no_type'] == B_[i]['summary']['correct_content_no_type'] for i in B_ if i in A_)}/{len(ty)}")
    return 0


_NAMES: dict = {}


def _names(tag: str) -> dict:
    """rescore_v3.corpus_for와 같은 규칙: 실행 요약에 적힌 말뭉치로 조항 대응표를 만든다."""
    cp = ROOT / "data" / "legal_corpus.json"
    sp = OUT / f"summary_{tag}.json"
    if sp.exists():
        c = (json.loads(sp.read_text(encoding="utf-8")).get("config") or {}).get("corpus")
        if c and (ROOT / c).exists():
            cp = ROOT / c
    if str(cp) not in _NAMES:
        from test_grader_v3 import unit_names
        _NAMES[str(cp)] = unit_names(cp)
    return _NAMES[str(cp)]


if __name__ == "__main__":
    sys.exit(main())
