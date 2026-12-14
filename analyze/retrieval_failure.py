#!/usr/bin/env python3
"""Naive RAG 검색 실패 원인 분석 (LLM 생성 없음, 검색만).

① 개발 42 + 보류 28문항에서 벡터·BM25(글자 2-gram)·하이브리드(RRF)·BM25(Kiwi 형태소, 곡선 비교용)의
   k=1~128 정답 근거 검색률(전부 회수율·평균 재현율)을 근거 1개 / 2개 이상으로 나눠 재고, 문항·정답 조항별 순위를 남긴다.
② 벡터 k=4(Naive RAG 베이스라인)에서 놓친 정답 조항을 자동 1차 분류해 저자 검수 시트와 유형별 건수 표를 만든다.

검색 단위는 Naive RAG와 같은 500자 고정 청크(겹침 100). 정답 조항이 청크에 '온전히' 들어 있을 때 찾은 것으로 본다
(베이스라인 평가와 같은 기준). '일부만 걸친 청크도 인정'한 순위는 참고로 함께 기록한다.
임베딩은 results/retrieval_fail/emb_cache.npz에 캐시한다(OpenAI 임베딩이 호출마다 미세하게 달라 재현이 안 되는 문제).

    python analyze/retrieval_failure.py            # 측정 + 시트 생성
    python analyze/retrieval_failure.py --apply    # 검수 시트의 유형 열을 반영해 확정 건수 표
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.chunking import chunk_corpus, split_units  # noqa: E402

V2 = ROOT / "data" / "v2"
OUT = ROOT / "results" / "retrieval_fail"
SHEET = V2 / "retrieval_miss_review.csv"
KS = list(range(1, 129))
REPORT_KS = [1, 2, 4, 8, 16, 32, 64, 128]
MISS_K = 4
# 법 계열: 같은 계열 안의 법률·시행령·고시는 '다른 법'으로 보지 않는다
FAMILY = {"ecom": "전자상거래", "enf": "전자상거래", "ecomg": "전자상거래",
          "door": "방문판매", "doorenf": "방문판매", "contfee": "방문판매",
          "inst": "할부거래", "instenf": "할부거래", "term": "약관", "cons": "소비자기본", "consenf": "소비자기본",
          "std": "분쟁해결기준", "stdg": "분쟁해결기준"}
GENERAL_TITLE = re.compile(r"^정의$|다른 법률과의 관계|불리한 계약의 금지")
def is_table(chunk) -> bool:
    """분쟁해결기준 고시 별표(stdg-b*) 청크: 표가 텍스트로 와서 줄 긋기 문자와 짧은 단어가 섞여 있다."""
    return chunk.doc_ids[0].startswith("stdg-b")


TYPES = ["청킹 경계", "품목 불일치", "다른 법 조문 경쟁", "간접 근거", "짧은 단위", "어휘 격차", "기타"]
# 저자 검수에서만 쓰는 유형(자동 분류는 하지 않음): 별표 표 청크를 빼면 k=4 안에 드는 경우
REVIEW_TYPES = TYPES[:-1] + ["별표 표 청크 잠식", "기타"]
# 자동 분류 임계값 (10-29 첫 실행의 분포를 보고 정함)
SIM_COMPETE = 0.30   # 다른 법 청크와 정답 조항의 글자 2-gram 유사도(정답 조항 기준 포함률). 걸린 값 0.33~0.55
SHORT_LEN = 60       # 정답 조항 본문 글자 수
LEX_GAP = 0.10       # 정답 조항의 2-gram 중 질문에 나오는 비율. 벡터 k=4로 찾은 조항은 모두 0.07 이상(중앙값 0.13),
                     # 32위 밖 조항은 중앙값 0.07 → 그 사이. (처음 0.15는 놓친 조항의 89%에 걸려 구별력이 없었음)


# --------------------------------------------------------------------------- #
# 데이터
# --------------------------------------------------------------------------- #
def load_questions() -> list[dict]:
    qs = []
    for name, tag in (("questions_faq", "개발"), ("questions_heldout", "보류")):
        for l in (V2 / f"{name}.jsonl").open(encoding="utf-8"):
            if l.strip():
                q = json.loads(l)
                q["set"] = tag
                q["query"] = f"{q.get('background', '')}\n{q['question']}".strip()
                qs.append(q)
    return qs


def prefix(uid: str) -> str:
    return uid.split("-")[0]


def bigrams(text: str) -> set[str]:
    s = re.sub(r"\s+", "", text)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def contain(part: set[str], whole: set[str]) -> float:
    return len(part & whole) / len(part) if part else 0.0


# --------------------------------------------------------------------------- #
# 검색기
# --------------------------------------------------------------------------- #
class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.len.mean()
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for t in set(query):
            if t not in self.idf:
                continue
            f = np.array([d.get(t, 0) for d in self.tf], dtype=float)
            s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return s


def tok_bigram(text: str) -> list[str]:
    s = re.sub(r"\s+", "", text)
    return [s[i:i + 2] for i in range(len(s) - 1)]


_kiwi = None


def tok_kiwi(text: str) -> list[str]:
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    keep = ("NNG", "NNP", "NNB", "NR", "VV", "VA", "XR", "SL", "SN", "MAG")
    return [t.form for t in _kiwi.tokenize(text) if t.tag.startswith(keep)]


def embed_cached(texts: list[str]) -> np.ndarray:
    from rag.backends import OpenAIEmbedder
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "emb_cache.npz"
    cache = dict(np.load(path)) if path.exists() else {}
    keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    if todo:
        vecs = OpenAIEmbedder().embed([texts[i] for i in todo])
        for i, v in zip(todo, vecs):
            cache[keys[i]] = v
        np.savez(path, **cache)
        print(f"임베딩 {len(todo)}개 새로 받아 캐시")
    m = np.stack([cache[k] for k in keys]).astype(np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def rrf(*orders: np.ndarray, c: int = 60) -> np.ndarray:
    score = np.zeros(len(orders[0]))
    for order in orders:
        ranks = np.empty(len(order), dtype=int)
        ranks[order] = np.arange(1, len(order) + 1)
        score += 1.0 / (c + ranks)
    return np.argsort(-score, kind="stable")


# --------------------------------------------------------------------------- #
# ① 측정
# --------------------------------------------------------------------------- #
def gold_rank(order: np.ndarray, chunks, gold: str, partial_ok: bool = False) -> int | None:
    """정답 조항을 (온전히) 담은 첫 청크의 순위. 어떤 청크에도 없으면 None."""
    for r, j in enumerate(order, 1):
        c = chunks[j]
        if gold in c.units_full or (partial_ok and gold in c.units_partial):
            return r
    return None


def measure(qs, chunks):
    texts = [c.text for c in chunks]
    print(f"청크 {len(chunks)}개, 문항 {len(qs)}개, 정답 근거 {sum(len(q['contexts']) for q in qs)}개")
    cm = embed_cached(texts)
    qm = embed_cached([q["query"] for q in qs])
    bm_bi = BM25([tok_bigram(t) for t in texts])
    print("Kiwi 형태소 분석 중…")
    bm_kw = BM25([tok_kiwi(t) for t in texts])

    table = np.array([is_table(c) for c in chunks])
    orders = {}
    for i, q in enumerate(qs):
        vec = np.argsort(-(cm @ qm[i]), kind="stable")
        notable = vec[~table[vec]]  # 같은 순서에서 별표 표 청크만 뺀 것 (비교용)
        bi = np.argsort(-bm_bi.scores(tok_bigram(q["query"])), kind="stable")
        kw = np.argsort(-bm_kw.scores(tok_kiwi(q["query"])), kind="stable")
        orders[q["id"]] = {"vector": vec, "bm25_bigram": bi, "hybrid": rrf(vec, bi), "bm25_kiwi": kw,
                           "vector_notable": notable}
    return orders


def rank_table(qs, chunks, orders) -> list[dict]:
    rows = []
    for q in qs:
        for g in q["contexts"]:
            row = {"set": q["set"], "id": q["id"], "n_gold": len(q["contexts"]), "gold": g}
            for m, o in orders[q["id"]].items():
                row[f"rank_{m}"] = gold_rank(o, chunks, g)
            row["rank_vector_partial"] = gold_rank(orders[q["id"]]["vector"], chunks, g, partial_ok=True)
            rows.append(row)
    return rows


def curves(qs, ranks) -> list[dict]:
    by_q = defaultdict(list)
    for r in ranks:
        by_q[r["id"]].append(r)
    groups = {"전체": lambda q: True, "근거 1개": lambda q: len(q["contexts"]) == 1,
              "근거 2개+": lambda q: len(q["contexts"]) >= 2}
    out = []
    methods = ["vector", "bm25_bigram", "hybrid", "bm25_kiwi", "vector_notable", "vector_partial"]
    for sname in ("전체", "개발", "보류"):
        for gname, gf in groups.items():
            sel = [q for q in qs if gf(q) and (sname == "전체" or q["set"] == sname)]
            for m in methods:
                for k in KS:
                    full, rec = 0, 0.0
                    for q in sel:
                        hit = [r[f"rank_{m}"] is not None and r[f"rank_{m}"] <= k for r in by_q[q["id"]]]
                        full += all(hit)
                        rec += sum(hit) / len(hit)
                    out.append({"set": sname, "group": gname, "n": len(sel), "method": m, "k": k,
                                "all_recall": full / len(sel), "mean_recall": rec / len(sel)})
    return out


# --------------------------------------------------------------------------- #
# ② k=4 실패 분류
# --------------------------------------------------------------------------- #
def load_edges() -> set[tuple[str, str]]:
    """승인된 의미 관계 (src → dst): 인용·위임·예외·용어 정의."""
    with (ROOT / "data" / "edges.csv").open(encoding="utf-8-sig") as f:
        return {(r["src"], r["dst"]) for r in csv.DictReader(f) if r["approved"].strip().lower() == "y"}


def classify(q, g, chunks, order, units, edges) -> tuple[str, list[str], str]:
    """(대표 유형, 걸린 신호 전부, 판정 근거)."""
    top = [chunks[j] for j in order[:MISS_K]]
    u = units[g]
    gtext = u["text"]
    gbi = bigrams(gtext)
    signals, notes = [], []

    if not any(g in c.units_full for c in chunks):
        signals.append("청킹 경계")
        notes.append("어떤 청크에도 온전히 담기지 않음")
    elif any(g in c.units_partial for c in top):
        signals.append("청킹 경계")
        notes.append("상위 4개 청크에 일부만 걸침")

    if prefix(g) in ("std", "stdg"):
        other = []
        for c in top:
            for v in c.units_full + c.units_partial:
                if prefix(v) in ("std", "stdg") and units[v]["item"] != u["item"]:
                    other.append(units[v]["item"])
        if other:
            signals.append("품목 불일치")
            notes.append(f"정답 품목 '{u['item'][:30]}' / 상위에 '{Counter(other).most_common(1)[0][0][:30]}'")

    fam = FAMILY.get(prefix(g), prefix(g))
    best = (0.0, "")
    for c in top:
        cfam = {FAMILY.get(prefix(d), prefix(d)) for d in c.doc_ids}
        if fam not in cfam:
            s = contain(gbi, bigrams(c.text))
            if s > best[0]:
                best = (s, c.chunk_id)
    if best[0] >= SIM_COMPETE:
        signals.append("다른 법 조문 경쟁")
        notes.append(f"다른 법 청크 {best[1]} 유사도 {best[0]:.2f}")

    # 간접 근거: 질문 내용을 직접 다루지 않는 일반 조항, 또는 질문과 더 가까운 다른 정답 조항이 가리켜서 닿는 조항
    # (처음엔 관계만 있으면 간접으로 봐서, 직접 답인 door-31이 door-52에 언급된다는 이유로 간접이 됐음)
    lex = contain(gbi, bigrams(q["query"]))
    general = bool(GENERAL_TITLE.search(u["title"]))
    via = [o for o in q["contexts"] if o != g
           and any((a, b) in edges for a in (o, units[o]["doc"]) for b in (g, u["doc"]))
           and contain(bigrams(units[o]["text"]), bigrams(q["query"])) > lex]
    if general or via:
        signals.append("간접 근거")
        notes.append(("일반 조항: " + u["title"]) if general else f"질문에 더 가까운 정답 조항이 가리킴: {','.join(via)}")

    if len(gtext) < SHORT_LEN:
        signals.append("짧은 단위")
        notes.append(f"본문 {len(gtext)}자")

    notes.append(f"질문 어휘 겹침 {lex:.2f}")
    if lex < LEX_GAP:
        signals.append("어휘 격차")

    main = next((t for t in TYPES if t in signals), "기타")
    return main, signals, "; ".join(notes)


def unit_info(corpus) -> dict[str, dict]:
    out = {}
    for d in corpus["documents"]:
        for u in split_units(d):
            item = d["doc_id"] if prefix(d["doc_id"]) == "std" else (u.label or d.get("title", ""))
            out[u.unit_id] = {"text": u.text, "label": u.label, "doc": d["doc_id"],
                              "title": d.get("title", "") or "", "item": item}
    return out


def build_sheet(qs, chunks, orders, ranks, units) -> list[dict]:
    edges = load_edges()
    rk = {(r["id"], r["gold"]): r for r in ranks}
    rows = []
    for q in qs:
        order = orders[q["id"]]["vector"]
        for g in q["contexts"]:
            r = rk[(q["id"], g)]
            if r["rank_vector"] is not None and r["rank_vector"] <= MISS_K:
                continue
            main, sig, note = classify(q, g, chunks, order, units, edges)
            top = []
            for n, j in enumerate(order[:MISS_K], 1):
                c = chunks[j]
                ids = ",".join(c.units_full[:4]) or "(온전한 조항 없음)"
                top.append(f"{n}. {c.chunk_id} [{ids}] {c.text[:80].replace(chr(10), ' ')}")
            rows.append({
                "세트": q["set"], "faq_id": q["id"], "정답 근거 수": len(q["contexts"]),
                "질문": q["query"], "정답 조항": g, "정답 조항 원문": units[g]["text"][:500],
                "조항 길이": len(units[g]["text"]),
                "벡터 순위": r["rank_vector"] or "없음", "벡터 순위(일부 포함 인정)": r["rank_vector_partial"] or "없음",
                "BM25(2-gram) 순위": r["rank_bm25_bigram"] or "없음", "하이브리드 순위": r["rank_hybrid"] or "없음",
                "벡터 순위(별표 표 제외)": r["rank_vector_notable"] or "없음",
                "상위 4개 중 별표 표 청크 수": sum(is_table(chunks[j]) for j in order[:MISS_K]),
                "벡터 상위 4개 청크": "\n".join(top),
                "자동 유형": main, "걸린 신호": "|".join(sig), "판정 근거": note,
                "유형": "", "메모": ""})
    return rows


def count_table(rows, type_col: str, types: list[str] = TYPES) -> str:
    lines = ["| 유형 | 전체 | 개발 | 보류 | 근거 1개 문항 | 근거 2개+ 문항 |", "|---|---|---|---|---|---|"]
    for t in types:
        g = [r for r in rows if r[type_col] == t]
        if not g:
            continue
        lines.append(f"| {t} | {len(g)} | {sum(r['세트'] == '개발' for r in g)} | {sum(r['세트'] == '보류' for r in g)} | "
                     f"{sum(int(r['정답 근거 수']) == 1 for r in g)} | {sum(int(r['정답 근거 수']) >= 2 for r in g)} |")
    lines.append(f"| **합계** | {len(rows)} | {sum(r['세트'] == '개발' for r in rows)} | {sum(r['세트'] == '보류' for r in rows)} | "
                 f"{sum(int(r['정답 근거 수']) == 1 for r in rows)} | {sum(int(r['정답 근거 수']) >= 2 for r in rows)} |")
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report_curves(curve_rows) -> str:
    names = {"vector": "벡터", "bm25_bigram": "BM25 (2-gram)", "hybrid": "하이브리드 (RRF)",
             "bm25_kiwi": "BM25 (Kiwi, 비교)", "vector_notable": "벡터 (별표 표 청크 제외, 비교)",
             "vector_partial": "벡터 (일부 포함 인정, 참고)"}
    idx = {(r["set"], r["group"], r["method"], r["k"]): r for r in curve_rows}
    out = []
    for sname in ("전체", "개발", "보류"):
        n1, n2 = idx[(sname, "근거 1개", "vector", 1)]["n"], idx[(sname, "근거 2개+", "vector", 1)]["n"]
        out.append(f"\n### {sname} (근거 1개 {n1}문항 / 2개 이상 {n2}문항) — 칸: 전부 회수율 · 평균 재현율\n")
        out.append("| 방법 | 근거 | " + " | ".join(f"k={k}" for k in REPORT_KS) + " |")
        out.append("|---|---|" + "---|" * len(REPORT_KS))
        for m, label in names.items():
            for gname in ("근거 1개", "근거 2개+"):
                cells = [f"{idx[(sname, gname, m, k)]['all_recall']:.0%} · {idx[(sname, gname, m, k)]['mean_recall']:.0%}"
                         for k in REPORT_KS]
                out.append(f"| {label} | {gname} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="검수 시트의 '유형' 열을 반영해 확정 건수 표 출력")
    ap.add_argument("--sheet", type=Path, default=SHEET, help="--apply에 쓸 검수 시트 (기본: 자동 분류 시트)")
    args = ap.parse_args()

    if args.apply:
        rows = list(csv.DictReader(args.sheet.open(encoding="utf-8-sig")))
        for r in rows:
            r["확정 유형"] = r["유형"].strip() or r["자동 유형"]
        bad = sorted({r["확정 유형"] for r in rows} - set(REVIEW_TYPES))
        if bad:
            print(f"[경고] 정해진 유형이 아닌 값: {bad} (허용: {REVIEW_TYPES})")
        changed = sum(r["확정 유형"] != r["자동 유형"] for r in rows)
        print(f"검수 반영: {len(rows)}건 중 검수에서 바꾼 유형 {changed}건\n")
        table = count_table(rows, "확정 유형", REVIEW_TYPES)
        moved = Counter((r["자동 유형"], r["확정 유형"]) for r in rows if r["확정 유형"] != r["자동 유형"])
        table += "\n\n자동 → 확정 (바뀐 것만):\n" + "\n".join(f"- {a} → {b}: {n}" for (a, b), n in moved.most_common())
        (OUT / "miss_types_final.md").write_text(table + "\n", encoding="utf-8")
        print(table)
        return 0

    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    qs = load_questions()
    chunks = chunk_corpus(corpus, strategy="fixed")
    units = unit_info(corpus)
    orders = measure(qs, chunks)
    ranks = rank_table(qs, chunks, orders)
    write_csv(OUT / "gold_ranks.csv", ranks)
    curve_rows = curves(qs, ranks)
    write_csv(OUT / "topk_curves.csv", curve_rows)
    rep = report_curves(curve_rows)
    (OUT / "topk_summary.md").write_text(rep + "\n", encoding="utf-8")
    print(rep)

    sheet = build_sheet(qs, chunks, orders, ranks, units)
    write_csv(SHEET, sheet)
    table = count_table(sheet, "자동 유형")
    (OUT / "miss_types_auto.md").write_text(table + "\n", encoding="utf-8")
    print(f"\n## 벡터 k={MISS_K}에서 놓친 정답 근거 {len(sheet)}개 — 자동 1차 분류\n")
    print(table)
    sig = Counter(s for r in sheet for s in r["걸린 신호"].split("|") if s)
    print("\n신호별(중복 포함):", dict(sig))
    print(f"\n시트: {SHEET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
