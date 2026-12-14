#!/usr/bin/env python3
"""(D) 임베딩 교체 — 검색만 비교 (12-05, docs/final_candidates.md 2절 (D)). Anthropic 호출 없음, v2 그래프는 바꾸지 않는다.

    ITEM_VERSION=i4 ITEM_MODEL=gpt-4o NEO4J_URI=bolt://localhost:7688 python kg/eval_embed.py --models small,large,bge-m3

후보 벡터는 파일(results/kg/emb_<모델>.npy + 단위 ID 목록)로 두고, retrieve.entry의 벡터 검색만 Python 안의 코사인 상위 pool(400) → 범위 후필터로
바꿔 끼운다(Neo4j 벡터 색인과 같은 방식, 색인은 근사 HNSW이고 여기는 정확 계산이라 지금 모델도 이 방식으로 다시 재서 기준으로 쓴다).
묶음은 v2-final과 같은 방법(rag/v2_online.build_inputs: fill61 + 업종 자리, 라우팅·품목·범위 판별은 캐시).
단위 글은 그래프 적재 때와 같은 f"{path} {text}"(kg/build_graph.embed_text).
지표(개발 42): 명시 근거 재현(/82)·전부 포함(근거 1개 / 2개+), 필요 근거 재현(/124)·전부 포함 — kg/eval_v2.report와 같은 셈('a|b'는 대표 ID).
출력: results/kg/packs_v2eval_emb_<모델>.json, 표준출력 표.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]
RK = ROOT / "results" / "kg"
OPENAI = {"small": "text-embedding-3-small", "large": "text-embedding-3-large"}
HF = {"bge-m3": "BAAI/bge-m3"}


def unit_rows(d) -> list[dict]:
    recs, _, _ = d.execute_query("MATCH (u:Unit) WHERE u.embedding IS NOT NULL RETURN u.unit_id AS id, u.path AS path, u.text AS text ORDER BY u.unit_id")
    return [{"id": r["id"], "t": f"{r['path'] or ''} {r['text'] or ''}".strip()} for r in recs]


class HFEmbedder:
    def __init__(self, name: str):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, use_safetensors=True).to(self.dev).eval()
        if self.dev == "cuda":
            self.model.half()

    def __call__(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=1024, return_tensors="pt").to(self.dev)
                h = self.model(**enc).last_hidden_state[:, 0]  # bge-m3 dense = [CLS], 정규화
                out.append(self.torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)


def openai_embed(model: str, texts: list[str]) -> np.ndarray:
    from rag.backends import _openai_client
    c, out = _openai_client(), []
    for i in range(0, len(texts), 100):
        out += [x.embedding for x in c.embeddings.create(model=model, input=texts[i:i + 100]).data]
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def unit_vectors(name: str, rows: list[dict], d) -> np.ndarray:
    ids = [r["id"] for r in rows]
    h = hashlib.sha1("\n".join(ids).encode()).hexdigest()[:10]
    f = RK / f"emb_{name}_{h}.npy"
    if f.exists():
        return np.load(f)
    if name == "small":  # 그래프에 실린 벡터 그대로(같은 모델·같은 글)
        recs, _, _ = d.execute_query("MATCH (u:Unit) WHERE u.embedding IS NOT NULL RETURN u.unit_id AS id, u.embedding AS e ORDER BY u.unit_id")
        assert [r["id"] for r in recs] == ids
        v = np.array([r["e"] for r in recs], dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
    elif name in OPENAI:
        v = openai_embed(OPENAI[name], [r["t"] for r in rows])
    else:
        v = HFEmbedder(HF[name])([r["t"] for r in rows])
    np.save(f, v)
    return v


def install(name: str, ids: list[str], V: np.ndarray, hf=None):
    """retrieve.entry의 벡터 검색과 embed_query를 바꿔 끼운다."""
    import retrieve as R
    if name in OPENAI:
        def q_embed(t: str) -> list[float]:
            from rag.backends import _openai_client
            return _openai_client().embeddings.create(model=OPENAI[name], input=[t]).data[0].embedding
    else:
        def q_embed(t: str) -> list[float]:
            return hf([t])[0].tolist()
    R.embed_query = q_embed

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
            v = np.array(vec or q_embed(question), dtype=np.float32)
            v /= np.linalg.norm(v)
            top = np.argsort(-(V @ v))[:pool]
            r = 0
            for j in top:  # 상위 pool개를 받은 뒤 범위로 거른다(Neo4j queryNodes + WHERE와 같은 후필터)
                if allowed is None or ids[j] in allowed:
                    ranks[ids[j]] = ranks.get(ids[j], 0) + 1 / (60 + r)
                    r += 1
        return sorted(ranks.items(), key=lambda x: -x[1])[:k]
    R.entry = entry


def report(name: str, packs: dict, explicit: dict, needed: dict, canon) -> dict:
    packs = canon({i: {"fill61": p} for i, p in packs.items()})
    res = {}
    for nm, gold in (("명시", explicit), ("필요", needed)):
        total = sum(len(g) for g in gold.values())
        hit = sum(len(gold[i] & set(packs[i]["fill61"])) for i in gold)
        full = [i for i in gold if gold[i] <= set(packs[i]["fill61"])]
        one = [i for i in gold if len(explicit[i]) == 1]
        many = [i for i in gold if len(explicit[i]) >= 2]
        res[nm] = {"hit": hit, "total": total, "full": len(full), "n": len(gold), "full_one": sum(i in full for i in one), "n_one": len(one),
                   "full_many": sum(i in full for i in many), "n_many": len(many)}
    res["size_median"] = statistics.median(len(p["fill61"]) for p in packs.values())
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="small,large,bge-m3")
    ap.add_argument("--neo4j-small", action="store_true", help="지금 경로 그대로(Neo4j 벡터 색인)도 한 줄 더")
    a = ap.parse_args()
    assert os.environ.get("ITEM_VERSION") == "i4" and os.environ.get("ITEM_MODEL") == "gpt-4o"
    assert os.environ.get("NEO4J_URI", "").endswith("7688")
    import eval_v2 as EV
    import retrieve as R
    from build_graph import connect
    from rag.v2_online import build_inputs
    qs, explicit, needed = EV.load_gold()
    d = connect()
    rows = unit_rows(d)
    ids = [r["id"] for r in rows]
    orig_entry, orig_embed = R.entry, R.embed_query
    results = {}
    names = (["neo4j-small"] if a.neo4j_small else []) + a.models.split(",")
    try:
        for name in names:
            R.entry, R.embed_query = orig_entry, orig_embed
            hf = None
            if name != "neo4j-small":
                V = unit_vectors(name, rows, d)
                hf = HFEmbedder(HF[name]) if name in HF else None
                install(name, ids, V, hf)
            packs = {}
            for q in qs:
                out = build_inputs(d, q["question"], q.get("background", ""), parallel=False)
                assert out["scope"] == "in_scope", q["id"]
                packs[q["id"]] = out["unit_ids"]
            (RK / f"packs_v2eval_emb_{name}.json").write_text(json.dumps({"graph": "v2", "embed": name, "packs": packs}, ensure_ascii=False), encoding="utf-8")
            results[name] = report(name, packs, explicit, needed, EV.canon)
            r = results[name]
            print(f"{name:12} 명시 {r['명시']['hit']}/{r['명시']['total']} 전부 {r['명시']['full']}/{r['명시']['n']} (1개 {r['명시']['full_one']}/{r['명시']['n_one']} · 2개+ {r['명시']['full_many']}/{r['명시']['n_many']}) | "
                  f"필요 {r['필요']['hit']}/{r['필요']['total']} 전부 {r['필요']['full']}/{r['필요']['n']} | 크기 중앙값 {r['size_median']}", flush=True)
            del hf
    finally:
        d.close()
    (RK / "eval_embed_1205.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
