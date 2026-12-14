#!/usr/bin/env python3
"""그래프 없는 베이스라인 B2용 '조 단위 청크' 색인 (11-12, 중간보고서 표 9).

B2 = 라우팅·질의 재작성은 유지하고, 조(Article)의 머리 문장과 항·호를 합친 한 청크로 재색인한 뒤 범위 안 하이브리드 검색 상위
청크의 단위를 예산(40)까지 넣는다. 그래프의 조 단위 진입·관계 확장이 "조 단위로 묶어 넣은 것" 이상의 기여를 하는지 가른다.

    (:Chunk {chunk_id, doc_id, unit_ids, text, embedding})
    조문 형식 문서(법률·시행령·고시 본문·지침) 634개 → 조 하나 = 청크 하나
    별표·공공데이터 기준(stdg-b*, consenf-b1, contfee-b0, std-*) → 단위 하나 = 청크 하나 (한 '조'가 수백~천 행이라 합칠 수 없음.
      임베딩 텍스트가 그래프 Unit과 같아 캐시가 그대로 맞는다)
    색인: fulltext chunk_text(cjk), vector chunk_embedding(cosine)

    python kg/build_chunks.py            # Chunk 노드 전부 지우고 다시 만든다 (임베딩 캐시 사용, 새 계산은 조 청크 634개뿐)
    python kg/build_chunks.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_graph import DATA, attach_embeddings, connect, header  # noqa: E402

ANNEX = re.compile(r"^[a-z]+-b\d")


def build_chunks(corpus: dict) -> list[dict]:
    out = []
    for d in corpus["documents"]:
        if d.get("handmade"):
            continue
        doc_id = d["doc_id"]
        units = d.get("units") or [{"unit_id": doc_id, "label": "", "text": d.get("text", "")}]
        if ANNEX.match(doc_id) or doc_id.startswith("std-"):
            for u in units:  # 그래프 Unit과 같은 path/text → 임베딩 캐시 재사용
                out.append({"chunk_id": u["unit_id"], "doc_id": doc_id, "unit_ids": [u["unit_id"]],
                            "path": f"{header(d)} {u.get('label', '')}".strip(), "text": u["text"]})
        else:
            text = "\n".join(f"{u.get('label', '')} {u['text']}".strip() for u in units)
            out.append({"chunk_id": doc_id, "doc_id": doc_id, "unit_ids": [u["unit_id"] for u in units],
                        "path": header(d), "text": text})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(DATA / "legal_corpus.json"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--embed-model", default=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"))
    args = ap.parse_args()
    chunks = build_chunks(json.loads(Path(args.corpus).read_text(encoding="utf-8")))
    n_art = sum(len(c["unit_ids"]) > 1 or not (ANNEX.match(c["doc_id"]) or c["doc_id"].startswith("std-")) for c in chunks)
    print(f"청크 {len(chunks)}개 (조 단위 {n_art}, 별표·기준 단위 {len(chunks) - n_art}), 최대 길이 {max(len(c['text']) for c in chunks):,}자")
    if args.dry_run:
        return 0
    n_new = attach_embeddings(chunks, args.embed_model)
    dim = len(chunks[0]["embedding"])
    print(f"임베딩: 새로 계산 {n_new}개, 캐시 {len(chunks) - n_new}개")
    d = connect()
    try:
        d.execute_query("MATCH (c:Chunk) DETACH DELETE c")
        d.execute_query("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (n:Chunk) REQUIRE n.chunk_id IS UNIQUE")
        d.execute_query("CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (n:Chunk) ON EACH [n.text, n.path] "
                        "OPTIONS {indexConfig: {`fulltext.analyzer`: 'cjk'}}")
        d.execute_query("CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS FOR (n:Chunk) ON (n.embedding) "
                        "OPTIONS {indexConfig: {`vector.dimensions`: $dim, `vector.similarity_function`: 'cosine'}}", {"dim": dim})
        rows = [{k: c[k] for k in ("chunk_id", "doc_id", "unit_ids", "path", "text", "embedding")} for c in chunks]
        for i in range(0, len(rows), 200):
            d.execute_query("UNWIND $rows AS r MERGE (c:Chunk {chunk_id: r.chunk_id}) SET c.doc_id = r.doc_id, "
                            "c.unit_ids = r.unit_ids, c.path = r.path, c.text = r.text, c.embedding = r.embedding",
                            {"rows": rows[i:i + 200]})
        n = d.execute_query("MATCH (c:Chunk) RETURN count(c) AS n")[0][0]["n"]
        print(f"Chunk 노드 {n}개 적재 완료")
    finally:
        d.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
