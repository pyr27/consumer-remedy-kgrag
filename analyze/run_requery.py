#!/usr/bin/env python3
"""2단계 후보 (A) 재요청 (12-05, 규칙 docs/final_candidates.md 2절 (A) — 결과 전에 고정).

    python analyze/run_requery.py --base v20_cand_m5o_r1_dev --tag cA_m5o_r1_dev

기준 실행의 답변 가운데 analyze/neg_assert.flagged가 문장을 찾은 답변만, 같은 시스템 프롬프트(p1b_rec, 캐시)·같은 사용자 메시지(같은 묶음)에
[원래 답변(assistant), 재요청 메시지]를 이어 Sonnet 5.5 medium으로 1회 다시 생성한다(스트리밍, 시간 기록). 나머지 답변은 그대로 복사.
출력: results/v2/run_<tag>.json(기준 실행과 같은 형식 + requery 칸), summary_<tag>.json(기준 config 복사 + 이 실행의 값).
채점은 judge_batch_anthropic.py로 실행 전체를 넘긴다 — 복사한 답변은 글이 같아 기준 채점 캐시가 그대로 쓰이고(비용 0), 새 답변만 요청이 나간다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "analyze")]
OUT = ROOT / "results" / "v2"
MSG = ("앞 답변에서 다음 문장은 근거 조항 없이 '적용되지 않는다'고 단정했습니다: {sents}. [참고 자료]에서 그 판단의 근거 조항을 찾아 ID를 인용하거나, "
       "근거가 없으면 단정하지 말고 어떤 사실에 따라 달라지는지로 고쳐 답변 전체를 다시 쓰십시오.")


def requery_message(sents: list[str]) -> str:
    return MSG.format(sents=f'"{sents[0]}"' if len(sents) == 1 else "\n" + "\n".join(f'- "{s}"' for s in sents) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    import anthropic

    from evaluate_v2 import PROMPTS, USER_TMPL
    from neg_assert import flagged
    from rag import calllog
    base = json.loads((OUT / f"run_{a.base}.json").read_text(encoding="utf-8"))
    bsum = json.loads((OUT / f"summary_{a.base}.json").read_text(encoding="utf-8"))
    cfg = bsum["config"]
    assert cfg["prompt"] == "p1b_rec" and cfg["effort"] == "medium" and cfg["model"] == "claude-sonnet-5-5", cfg
    system = [{"type": "text", "text": PROMPTS["p1b_rec"], "cache_control": {"type": "ephemeral"}}]
    client = anthropic.Anthropic(max_retries=6)
    out, timing = [], []
    for r in base:
        sents = flagged(r["model_answer"])
        if not sents:
            out.append(r)
            continue
        user = USER_TMPL.format(background=r.get("background", ""), question=r["question"], context=r["context"])
        msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": r["model_answer"]},
                {"role": "user", "content": requery_message(sents)}]
        for attempt in range(4):
            t0, first, parts = time.time(), None, []
            try:
                with client.messages.stream(model="claude-sonnet-5-5", max_tokens=16000, system=system, output_config={"effort": "medium"}, messages=msgs) as st:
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
        cw, cr = u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0
        secs = time.time() - t0
        calllog.log(stage="generate(requery_A)", provider="anthropic", model="claude-sonnet-5-5", tin=u.input_tokens + cw + cr, cached=cr,
                    cache_write=cw, tout=u.output_tokens, seconds=secs, ttft=(first - t0) if first else None, qid=r["id"])
        text = "".join(parts).strip()
        rec = {"sentences": sents, "original_answer": r["model_answer"], "ttft": (first - t0) if first else None, "seconds": secs,
               "usage": {"input": u.input_tokens, "cache_write": cw, "cache_read": cr, "output": u.output_tokens}, "stop_reason": final.stop_reason}
        out.append({**r, "model_answer": text, "requery": rec})
        timing.append(rec)
        print(f"  {r['id']} 문장 {len(sents)} → 다시 씀 {len(text)}자, 첫 글자 {rec['ttft']:.2f}초, 전체 {secs:.1f}초", flush=True)
    (OUT / f"run_{a.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cfg2 = {**cfg, "candidate": "A_requery", "base_run": a.base, "n_requery": len(timing)}
    (OUT / f"summary_{a.tag}.json").write_text(json.dumps({"config": cfg2}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"다시 쓴 답변 {len(timing)}/{len(base)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
