#!/usr/bin/env python3
"""Gemini Batch API 호출 (12-04). 실시간 경로(analyze/grade_v3._gemini_json)와 같은 요청 본문을 묶어 보낸다 — 표준 단가의 50%.

    from gemini_batch import run_batch
    results = run_batch(model, [(key, text), ...], thinking_level="low")   # {key: {"data", "usage"} 또는 {"error"}}

요청 하나의 본문은 실시간 경로와 글자까지 같다: contents[0].parts[0].text = 프롬프트, generationConfig = {temperature 0, responseMimeType application/json,
thinkingConfig.thinkingLevel}. 묶음은 인라인 요청(문서: 전체 20MB 미만)으로 보내고, 크면 여러 묶음으로 나눈다.
문서(aistudio.google.com/docs/batch-api, 12-04 확인): 목표 처리 시간 24시간(대개 훨씬 빠름), 48시간 넘으면 JOB_STATE_EXPIRED, generateContent만 지원,
"표준 요청에 쓰는 설정은 무엇이든 넣을 수 있다". 결과 JSON의 경로는 문서의 REST 예시로 확인하지 못해 실제 응답으로 확인했다(_find_responses).
키 값은 출력하지 않는다. 원 응답은 results/v2/batch_raw/<이름>.json에 남긴다(디버깅용, git 제외).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "v2" / "batch_raw"
BASE = "https://generativelanguage.googleapis.com/v1beta"
MAX_BYTES = 15_000_000  # 인라인 한도 20MB보다 낮게
DONE = ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED",
        "BATCH_STATE_SUCCEEDED", "BATCH_STATE_FAILED", "BATCH_STATE_CANCELLED", "BATCH_STATE_EXPIRED")


def _http(method: str, url: str, body: dict | None = None) -> dict:
    key = os.environ["GOOGLE_API_KEY"]
    last = ""
    for attempt in range(6):
        req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, method=method,
                                     headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=180))
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code} " + e.read().decode()[:300].replace(key, "<가림>")
            if e.code not in (429, 500, 503):
                raise RuntimeError(last)
            time.sleep(10 * (attempt + 1))
        except Exception as e:
            last = type(e).__name__
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"gemini batch 호출 실패: {last}")


def request_body(text: str, thinking_level: str) -> dict:
    """실시간 경로(grade_v3._gemini_json)의 body와 같다."""
    return {"contents": [{"parts": [{"text": text}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "thinkingConfig": {"thinkingLevel": thinking_level}}}


def _state(d: dict) -> str:
    return str(d.get("state") or (d.get("metadata") or {}).get("state") or "")


def _find_responses(d) -> list | None:
    """결과 JSON 어디에 있든 inlinedResponses 목록을 찾는다(경로가 문서에 REST로 나와 있지 않아 재귀로 찾음)."""
    if isinstance(d, dict):
        for k in ("inlinedResponses", "inlined_responses"):
            v = d.get(k)
            if isinstance(v, list):
                return v
            if isinstance(v, dict):
                got = _find_responses(v)
                if got is not None:
                    return got
        for v in d.values():
            got = _find_responses(v)
            if got is not None:
                return got
    return None


def _parse(model: str, thinking_level: str, resp: dict) -> dict:
    parts = (resp.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    u = resp.get("usageMetadata", {})
    try:
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    return {"data": data, "usage": {"model": model + "-batch", "version": resp.get("modelVersion", ""), "thinking_level": thinking_level, "batch": True,
                                    "in": u.get("promptTokenCount", 0), "cached": u.get("cachedContentTokenCount", 0) or 0,
                                    "out": u.get("candidatesTokenCount", 0) or 0, "thinking": u.get("thoughtsTokenCount", 0) or 0}}


def run_batch(model: str, items: list[tuple[str, str]], thinking_level: str = "low", name: str = "grade_v3", poll: int = 20, max_wait: int = 6 * 3600) -> dict:
    """items = [(key, 프롬프트 글)]. 끝날 때까지 기다렸다가 {key: {"data", "usage"} | {"error": …}}를 돌려준다."""
    RAW.mkdir(parents=True, exist_ok=True)
    chunks, cur, size = [], [], 0
    for k, text in items:
        r = {"request": request_body(text, thinking_level), "metadata": {"key": k}}
        n = len(json.dumps(r, ensure_ascii=False).encode())
        if cur and size + n > MAX_BYTES:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += n
    if cur:
        chunks.append(cur)
    out: dict = {}
    jobs = []
    resume = os.environ.get("GEMINI_BATCH_RESUME", "").strip()  # 12-12: 이미 제출한 묶음 이름(batches/…)을 이어서 기다린다 — 중복 제출 방지, 묶음 1개일 때만
    if resume:
        if len(chunks) != 1:
            raise RuntimeError("GEMINI_BATCH_RESUME은 묶음 1개일 때만 쓴다")
        jobs.append((resume, chunks[0]))
        os.environ.pop("GEMINI_BATCH_RESUME", None)  # 다음 회전(재확인)은 새로 제출
        print(f"  [batch] 이어 받기 {resume} 요청 {len(chunks[0])}개", flush=True)
        chunks = []
    for ci, reqs in enumerate(chunks):
        d = _http("POST", f"{BASE}/models/{model}:batchGenerateContent",
                  {"batch": {"display_name": f"{name}-{int(time.time())}-{ci}", "input_config": {"requests": {"requests": reqs}}}})
        jobs.append((d.get("name", ""), reqs))
        print(f"  [batch] 제출 {d.get('name', '?')} 요청 {len(reqs)}개", flush=True)
    for jname, reqs in jobs:
        t0 = time.time()
        while True:
            d = _http("GET", f"{BASE}/{jname}")
            st = _state(d)
            if st in DONE or d.get("done") is True:
                break
            if time.time() - t0 > max_wait:
                raise RuntimeError(f"batch {jname} 대기 시간 초과(상태 {st})")
            time.sleep(poll)
        (RAW / (jname.replace("/", "_") + ".json")).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print(f"  [batch] {jname} {st or 'done'} ({time.time() - t0:.0f}s)", flush=True)
        resps = _find_responses(d)
        if resps is None:
            for r in reqs:
                out[r["metadata"]["key"]] = {"error": f"결과에 inlinedResponses 없음(상태 {st})"}
            continue
        for idx, item in enumerate(resps):
            k = (item.get("metadata") or {}).get("key") or reqs[idx]["metadata"]["key"]  # 키가 없으면 제출 순서로
            if "response" in item:
                out[k] = _parse(model, thinking_level, item["response"])
            else:
                out[k] = {"error": json.dumps(item.get("error") or item, ensure_ascii=False)[:300]}
    return out


if __name__ == "__main__":  # 작은 확인: 두 요청
    got = run_batch("gemini-4-hydrogen", [("a", 'JSON으로만 답하십시오: {"n": 1 + 1의 값}'), ("b", 'JSON으로만 답하십시오: {"word": "사과"를 영어로}')], name="probe")
    for k, v in got.items():
        print(k, json.dumps(v, ensure_ascii=False)[:300])
