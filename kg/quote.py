#!/usr/bin/env python3
"""예상 질문 색인(QuOTE, arXiv 2502.10976) — 사후 탐색 (12-07 저자 지시, docs/quote_v1.md). 기본 경로(v2-final·v2-final-b)는 바꾸지 않는다.

    NEO4J_URI=bolt://localhost:7688 python kg/quote.py gen      # 단위마다 예상 질문 3~5개(gpt-4o-mini) → results/kg/quote_questions.jsonl (이어 쓰기)
    NEO4J_URI=bolt://localhost:7688 python kg/quote.py embed    # 예상 질문 임베딩(text-embedding-3-small) → results/kg/quote_qemb_<해시>.npy

- 입력은 단위 본문과 법령·품목 이름(그래프의 path, 품목 Category 이름)만이다. 평가 문항·기준 답·요점표는 넣지 않는다.
- 켜는 법(옵션): install(use_quote=True)이 retrieve.entry의 벡터 검색을 '단위 벡터 + 예상 질문 벡터' 정확 코사인으로 바꿔 끼운다.
  예상 질문 항목은 (예상 질문, 원 단위)이고, 순위를 매긴 뒤 원 단위 기준으로 중복을 지운다(처음 나온 자리 = 그 단위의 최고 점수).
  fulltext 쪽과 RRF, 범위 후필터, pool은 그대로다. use_quote=False는 같은 정확 코사인에 단위 벡터만(= kg/eval_embed.py의 small, Neo4j 색인과 같은 결과였음).
- Neo4j 그래프와 기존 색인은 건드리지 않는다(예상 질문은 파일로만 둔다).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]
RK = ROOT / "results" / "kg"
QFILE = RK / "quote_questions.jsonl"
QVEC_CACHE = RK / "quote_query_vec_cache.jsonl"
GEN_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"  # retrieve.EMBED_MODEL 기본값과 같다

SYSTEM = """당신은 한국 소비자 법령·고시 자료의 검색 색인을 만드는 도우미입니다.
아래에 법령(또는 고시·지침·분쟁해결기준)의 한 단위(조·항·호·목, 또는 기준표의 한 행·비고)가 주어집니다.
이 단위의 내용만으로 답할 수 있는, 일반 소비자가 실제로 물어볼 법한 질문을 3~5개 만드십시오.

규칙
- 소비자가 상담 창구나 검색창에 쓰는 일상적인 말투로, 질문마다 한 문장으로 씁니다.
- 조문 번호나 법령 이름을 그대로 옮기기보다, 그 단위가 다루는 상황·물건·서비스·기간·금액을 질문에 드러냅니다.
- 이 단위의 내용으로 답할 수 없는 것은 묻지 않습니다. 내용을 지어내지 않습니다.
- 정의·위임·절차처럼 소비자 질문과 거리가 먼 단위라도, 그 내용을 궁금해할 사람이 물을 질문을 만듭니다.
- 질문끼리 겹치지 않게, 서로 다른 각도에서 묻습니다.

출력은 JSON 하나만: {"questions": ["질문1", "질문2", ...]}"""

USER = """[자료 위치] {path}
[법령·고시 이름] {law}
[품목] {items}
[단위 본문]
{text}"""


def units(driver) -> list[dict]:
    recs, _, _ = driver.execute_query(
        """MATCH (u:Unit) WHERE u.embedding IS NOT NULL
           OPTIONAL MATCH (l:Law)-[:HAS_ARTICLE]->(:Article)-[:HAS_UNIT]->(u)
           OPTIONAL MATCH (c:Category {kind: 'item'})-[:APPLIES_TO]->(u)
           RETURN u.unit_id AS id, u.path AS path, u.text AS text, head(collect(DISTINCT l.name)) AS law, collect(DISTINCT c.name) AS items
           ORDER BY u.unit_id""")
    return [{"id": r["id"], "path": r["path"] or "", "text": r["text"] or "", "law": r["law"] or "", "items": [x for x in r["items"] if x]} for r in recs]


def user_msg(u: dict) -> str:
    return USER.format(path=u["path"], law=u["law"] or "(없음)", items=", ".join(u["items"]) or "(없음)", text=u["text"])


def key_of(u: dict) -> str:
    return hashlib.sha1((GEN_MODEL + "\n" + SYSTEM + "\n" + user_msg(u)).encode()).hexdigest()[:16]


def load_questions() -> dict[str, dict]:
    out = {}
    if QFILE.exists():
        for line in QFILE.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["unit_id"]] = r
    return out


def gen(workers: int = 16, limit: int | None = None) -> None:
    from build_graph import connect
    import rag.calllog as calllog
    from rag.backends import _openai_client
    d = connect()
    try:
        us = units(d)
    finally:
        d.close()
    have = load_questions()
    todo = [u for u in us if have.get(u["id"], {}).get("key") != key_of(u)][:limit]
    print(f"단위 {len(us)}, 이미 만든 것 {len(us) - len(todo) if limit is None else len(have)}, 이번에 만들 것 {len(todo)}", flush=True)
    client, lock, done = _openai_client(), threading.Lock(), [0]

    def one(u):
        with calllog.stage("quote_gen", qid=u["id"]):
            for attempt in range(3):
                try:
                    r = client.chat.completions.create(model=GEN_MODEL, temperature=0, response_format={"type": "json_object"},
                                                       messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(u)}])
                    qs = [q.strip() for q in json.loads(r.choices[0].message.content).get("questions", []) if isinstance(q, str) and q.strip()]
                    if qs:
                        break
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:200]
                    qs = []
            rec = {"unit_id": u["id"], "key": key_of(u), "model": GEN_MODEL, "questions": qs[:5]}
            if not qs:
                rec["error"] = err if "err" in locals() else "empty"
        with lock:
            with QFILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[0] += 1
            if done[0] % 250 == 0:
                print(f"  {done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    got = load_questions()
    n = [len(got[u["id"]]["questions"]) for u in us if u["id"] in got]
    print(f"완료: 단위 {len(n)}/{len(us)}, 질문 {sum(n)}개, 0개인 단위 {sum(x == 0 for x in n)}, 3개 미만 {sum(x < 3 for x in n)}", flush=True)


def question_rows(unit_ids: list[str]) -> list[tuple[str, str]]:
    """(원 단위, 예상 질문) — 단위 ID 순, 질문 순."""
    got = load_questions()
    return [(u, q) for u in unit_ids for q in got.get(u, {}).get("questions", [])]


def embed(unit_ids: list[str]) -> tuple[list[str], np.ndarray]:
    import rag.calllog as calllog
    from rag.backends import _openai_client
    rows = question_rows(unit_ids)
    h = hashlib.sha1(("\n".join(f"{u}\t{q}" for u, q in rows) + EMBED_MODEL).encode()).hexdigest()[:10]
    f = RK / f"quote_qemb_{h}.npy"
    owners = [u for u, _ in rows]
    if f.exists():
        return owners, np.load(f)
    c, out = _openai_client(), []
    with calllog.stage("quote_embed"):
        for i in range(0, len(rows), 500):
            out += [x.embedding for x in c.embeddings.create(model=EMBED_MODEL, input=[q for _, q in rows[i:i + 500]]).data]
    v = np.array(out, dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    np.save(f, v)
    print(f"예상 질문 임베딩 {len(rows)}개 → {f.name}", flush=True)
    return owners, v


def unit_vectors(driver) -> tuple[list[str], np.ndarray]:
    """그래프에 실린 단위 벡터 그대로(같은 모델·같은 글) — kg/eval_embed.py의 small과 같은 파일을 쓴다."""
    recs, _, _ = driver.execute_query("MATCH (u:Unit) WHERE u.embedding IS NOT NULL RETURN u.unit_id AS id, u.embedding AS e ORDER BY u.unit_id")
    ids = [r["id"] for r in recs]
    v = np.array([r["e"] for r in recs], dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return ids, v


def memo_embed_query():
    """질문 임베딩을 파일에 고정한다(끔·켬이 같은 질문 벡터를 쓰게 — 호출마다 미세하게 달라지는 흔들림을 섞지 않는다)."""
    import retrieve as R
    cache = {}
    if QVEC_CACHE.exists():
        for line in QVEC_CACHE.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                cache[r["k"]] = r["v"]
    orig = R.embed_query
    lock = threading.Lock()

    def q_embed(text: str) -> list[float]:
        k = hashlib.sha1((R.EMBED_MODEL + "\n" + text).encode()).hexdigest()
        if k not in cache:
            v = orig(text)
            with lock:
                cache[k] = v
                with QVEC_CACHE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": k, "v": v}) + "\n")
        return cache[k]
    R.embed_query = q_embed
    return q_embed


def install(driver, use_quote: bool, quote_owners: list[str] | None = None, QV: np.ndarray | None = None):
    """retrieve.entry를 바꿔 끼운다. 벡터 쪽만 정확 코사인(단위 [+ 예상 질문]), fulltext·RRF·후필터·pool은 원래 entry와 같다."""
    import retrieve as R
    ids, UV = unit_vectors(driver)
    if use_quote:
        pos = {u: i for i, u in enumerate(ids)}
        owner_idx = np.array([pos[u] for u in quote_owners], dtype=np.int64)
        V = np.vstack([UV, QV])
        owner = np.concatenate([np.arange(len(ids)), owner_idx])
    else:
        V, owner = UV, np.arange(len(ids))

    def entry(driver, question, scope, k=8, pool=400, vec=None, mode="hybrid"):
        allowed = set(scope) if scope is not None else None
        ranks: dict[str, float] = {}
        if mode in ("hybrid", "fulltext"):
            q = R.LUCENE_SPECIAL.sub(" ", question).strip() or "소비자"
            recs, _, _ = driver.execute_query(
                """CALL db.index.fulltext.queryNodes('unit_text', $q, {limit: $pool}) YIELD node, score
                   WHERE $allowed IS NULL OR node.unit_id IN $allowed
                   RETURN node.unit_id AS id ORDER BY score DESC""", {"q": q, "pool": pool, "allowed": list(allowed) if allowed is not None else None})
            for r, rec in enumerate(recs):
                ranks[rec["id"]] = ranks.get(rec["id"], 0) + 1 / (60 + r)
        if mode in ("hybrid", "vector"):
            v = np.array(vec or R.embed_query(question), dtype=np.float32)
            v /= np.linalg.norm(v)
            order = np.argsort(-(V @ v), kind="stable")
            seen, top = set(), []
            for j in order:  # 항목 순위 → 원 단위 기준 중복 제거, 상위 pool개 단위
                u = int(owner[j])
                if u in seen:
                    continue
                seen.add(u)
                top.append(u)
                if len(top) >= pool:
                    break
            r = 0
            for u in top:  # 상위 pool개를 받은 뒤 범위로 거른다(Neo4j queryNodes + WHERE와 같은 후필터)
                if allowed is None or ids[u] in allowed:
                    ranks[ids[u]] = ranks.get(ids[u], 0) + 1 / (60 + r)
                    r += 1
        return sorted(ranks.items(), key=lambda x: -x[1])[:k]
    R.entry = entry
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "embed"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "gen":
        gen(a.workers, a.limit)
    else:
        from build_graph import connect
        d = connect()
        try:
            ids, _ = unit_vectors(d)
        finally:
            d.close()
        embed(ids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
