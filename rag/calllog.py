"""모든 모델 호출의 기록기 (12-02 저자 지시). 단계·모델·토큰·시간만 남긴다 — 키 값, 질문·답변 원문은 쓰지 않는다(qid만).

    import rag.calllog as calllog            # 들여오기만 하면 OpenAI·Anthropic SDK 호출이 자동으로 기록된다
    with calllog.stage("generate", qid="kca_0172"):   # 단계·문항 표시(없으면 단계 = 부른 함수 이름)
        ...
    calllog.log(stage="judge_point", provider="google", model=..., tin=..., tout=..., thinking=..., seconds=..., qid=...)   # SDK를 거치지 않는 호출(Gemini REST)

기록 파일: results/call_log.jsonl (git 제외). 한 줄 = {ts, script, stage, provider, model, in, cached, out, thinking, seconds, cost_usd, qid, ok[, ttft]}.
ttft(12-03) = 스트리밍 호출에서 요청부터 첫 글자까지의 시간(초). rag/stream.py·app/app.py가 남긴다.
cost_usd는 data/pricing.yaml 단가로 계산한 값(없는 모델은 null). 끄기: CALLLOG=0.
집계: python -m rag.calllog [--since 2026-12-02] [--by stage|model|script]
"""
from __future__ import annotations

import contextlib
import contextvars
import inspect
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "results" / "call_log.jsonl"
_ctx: contextvars.ContextVar[dict] = contextvars.ContextVar("calllog", default={})
_lock = threading.Lock()
_price = None
SCRIPT = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else ""


@contextlib.contextmanager
def stage(name: str, qid: str | None = None):
    tok = _ctx.set({**_ctx.get(), "stage": name, **({"qid": qid} if qid else {})})
    try:
        yield
    finally:
        _ctx.reset(tok)


def set_qid(qid: str | None) -> None:
    _ctx.set({**_ctx.get(), "qid": qid})


def _cost(model: str, tin: int, cached: int, tout: int, thinking: int, cache_write: int = 0) -> float | None:
    global _price
    if _price is None:
        try:
            import yaml
            _price = yaml.safe_load((ROOT / "data" / "pricing.yaml").read_text(encoding="utf-8"))["models"]
        except Exception:
            _price = {}
    p = _price.get(model) or next((v for k, v in sorted(_price.items(), key=lambda kv: -len(kv[0])) if model.startswith(k + "-20")), None)  # 정확한 이름 또는 날짜 붙은 스냅샷만
    if p is None:
        return None
    cin = p.get("cached_input", p.get("cache_read", p["input"]))
    return round(((tin - cached - cache_write) * p["input"] + cache_write * p.get("cache_write_5m", p["input"]) + cached * cin + (tout + thinking) * p["output"]) / 1e6, 6)


def _caller() -> str:
    for f in inspect.stack()[3:12]:
        fn = f.filename.replace("\\", "/")
        if "/site-packages/" not in fn and not fn.endswith("calllog.py") and f.function not in ("_chat_json", "<lambda>", "__call__", "_openai_json", "ask", "wrapper", "one"):
            return f"{Path(fn).stem}.{f.function}"
    return ""


def log(stage: str | None = None, provider: str = "", model: str = "", tin: int = 0, tout: int = 0, cached: int = 0, thinking: int = 0,
        seconds: float = 0.0, qid: str | None = None, ok: bool = True, ttft: float | None = None, cache_write: int = 0) -> None:
    if os.getenv("CALLLOG", "1") == "0":
        return
    c = _ctx.get()
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": SCRIPT, "stage": stage or c.get("stage") or _caller(), "provider": provider, "model": model,
           "in": tin, "cached": cached, "out": tout, "thinking": thinking, "seconds": round(seconds, 2),
           "cost_usd": _cost(model, tin, cached, tout, thinking, cache_write), **({"cache_write": cache_write} if cache_write else {}), "qid": qid or c.get("qid"), "ok": ok,
           **({"ttft": round(ttft, 2)} if ttft is not None else {})}  # ttft = 요청 → 화면에 나갈 첫 글자(스트리밍 호출만)
    try:
        with _lock:
            PATH.parent.mkdir(parents=True, exist_ok=True)
            with PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass  # 기록 실패가 본 작업을 멈추지 않게


def _wrap(cls, name: str, provider: str, usage_fn) -> None:
    orig = getattr(cls, name)
    if getattr(orig, "_calllog", False):
        return

    def wrapper(self, *a, **kw):
        t0 = time.time()
        try:
            r = orig(self, *a, **kw)
        except Exception:
            log(provider=provider, model=str(kw.get("model", "")), seconds=time.time() - t0, ok=False)
            raise
        try:
            log(provider=provider, model=str(kw.get("model", "")), seconds=time.time() - t0, **usage_fn(r))
        except Exception:
            pass
        return r
    wrapper._calllog = True
    setattr(cls, name, wrapper)


def install() -> None:
    try:
        from openai.resources.chat.completions import Completions
        from openai.resources.embeddings import Embeddings
        _wrap(Completions, "create", "openai", lambda r: {"tin": r.usage.prompt_tokens, "tout": r.usage.completion_tokens,
                                                         "cached": getattr(getattr(r.usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0})
        _wrap(Embeddings, "create", "openai", lambda r: {"tin": r.usage.prompt_tokens})
    except Exception:
        pass
    try:
        from anthropic.resources.messages import Messages
        _wrap(Messages, "create", "anthropic", lambda r: {"tin": r.usage.input_tokens + (getattr(r.usage, "cache_read_input_tokens", 0) or 0) + (getattr(r.usage, "cache_creation_input_tokens", 0) or 0),
                                                         "cached": getattr(r.usage, "cache_read_input_tokens", 0) or 0, "cache_write": getattr(r.usage, "cache_creation_input_tokens", 0) or 0, "tout": r.usage.output_tokens})
    except Exception:
        pass


install()


def main() -> int:
    import argparse
    from collections import defaultdict
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="")
    ap.add_argument("--by", default="stage", choices=["stage", "model", "script", "provider"])
    a = ap.parse_args()
    agg = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0.0])
    for line in PATH.open(encoding="utf-8") if PATH.exists() else []:
        r = json.loads(line)
        if r["ts"] < a.since:
            continue
        x = agg[(r[a.by], r["model"])]
        x[0] += 1
        x[1] += r["in"]
        x[2] += r["out"]
        x[3] += r["thinking"]
        x[4] += r["cost_usd"] or 0
        x[5] += r["seconds"]
    print(f"| {a.by} | 모델 | 호출 | 입력 | 출력 | thinking | 비용($) | 시간(s) |\n|---|---|---|---|---|---|---|---|")
    for (k, m), x in sorted(agg.items(), key=lambda kv: -kv[1][4]):
        print(f"| {k} | {m} | {x[0]} | {x[1]:,} | {x[2]:,} | {x[3]:,} | {x[4]:.3f} | {x[5]:.0f} |")
    print(f"합계 ${sum(x[4] for x in agg.values()):.2f}, 호출 {sum(x[0] for x in agg.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
