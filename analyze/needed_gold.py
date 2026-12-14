#!/usr/bin/env python3
"""'필요 근거' 후보 찾기 (저자 결정 11-29). 정답은 고치지 않는다 — 저자 검수용 후보 표만 만든다.

    python analyze/needed_gold.py packs --set dev        # B1 flat 61·범위 없는 flat 61 묶음을 다시 만들어 저장(검색만)
    python analyze/needed_gold.py candidates --set dev   # gold_mismatch_<set>.csv의 근거 누락·조건 불일치(확신 높음·보통) → 후보 unit

명시 근거 = 현재 정답(contexts, 소비자원 답변이 명시적으로 인용한 조문). 필요 근거 = 기준 답의 결론을 내는 데 필요한 조문 전부(명시 근거 + 누락분).
후보 찾기: ① 관련 unit·명시 근거와 같은 조의 단위(각 호·형제 항) ② 범위 없는 hybrid 검색 상위 15개(질의 = 기준 답의 해당 문장 + 설명)
          → Claude Opus 5.5가 후보 목록 안에서만 고름(0~3개) 또는 '말뭉치에 없음'. AI 판정, 저자 검수 전.
묶음 포함 여부: fill61·pack40 = 11-17 Sonnet 실행에 저장된 묶음, B1 flat 61·범위 없는 flat 61 = 이 스크립트가 다시 만든 묶음.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "kg")]
V2, RK, RV = ROOT / "data" / "v2", ROOT / "results" / "kg", ROOT / "results" / "v2"
SETS = {"dev": ("questions_faq.jsonl", "dev"), "heldout": ("questions_heldout.jsonl", "heldout")}
MODEL = "claude-opus-5-5"

PICK = """소비자 상담 기준 답의 한 부분을 받치는 조항을 후보 목록에서 고릅니다.

[질문]
{question}

[기준 답의 해당 부분]
{quote}

[지적된 문제]
{explain}

[현재 정답 근거(명시 근거)]
{gold}

[후보 조항] (ID | 법령·조 | 원문)
{cands}

규칙
- 기준 답의 해당 부분을 **직접** 받치는 조항만 고르십시오(0~3개). 내용이 같은 수치·조건·효과를 담고 있어야 합니다. 관련은 있지만 그 내용을 담지 않은 조항은 고르지 마십시오.
- 후보 목록에 없는 ID는 쓰지 마십시오. 맞는 조항이 후보에 없으면 picks를 []로 하고 in_corpus를 "후보에 없음"으로, 그 근거가 법령·고시가 아닌 자료(표준약관, 시정권고, 조정례 등)라서 말뭉치에 없을 것으로 보이면 "말뭉치 밖 자료"로 하십시오.
JSON 하나만: {{"picks": [{{"unit_id": "...", "why": "한 문장"}}], "in_corpus": "있음|후보에 없음|말뭉치 밖 자료", "note": ""}}"""


def load_qs(s):
    return {json.loads(l)["id"]: json.loads(l) for l in (V2 / SETS[s][0]).open(encoding="utf-8") if l.strip()}


def cmd_packs(s: str) -> int:
    from build_graph import connect
    from retrieve import analyze, embed_query, entry, route_items, scope_ids
    qs, d, out = load_qs(s), connect(), {}
    try:
        for q in qs.values():
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            info = analyze(d, text)
            cats = info["categories"]
            items = route_items(d, text) if "dispute_standard" in cats else None
            ftq = " ".join(info["keywords"]) if info.get("keywords") else text
            vec = embed_query(f"{text}\n쟁점: {info.get('issue', '')}\n용어: {', '.join(info.get('keywords') or [])}") if info.get("keywords") else embed_query(text)
            out[q["id"]] = {"b1_61": [u for u, _ in entry(d, ftq, scope_ids(d, cats, items), k=61, pool=400, vec=vec)],
                            "noroute61": [u for u, _ in entry(d, ftq, None, k=61, pool=400, vec=vec)]}
    finally:
        d.close()
    (RK / f"packs_flat61_{s}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    g = lambda c: sum(len(set(qs[i]["contexts"]) & set(out[i][c])) for i in qs)
    print(f"[{s}] 저장 packs_flat61_{s}.json — 명시 근거 재현 b1_61 {g('b1_61')}, noroute61 {g('noroute61')} / {sum(len(q['contexts']) for q in qs.values())}")
    return 0


def load_packs(s: str) -> dict[str, dict[str, set]]:
    tag = SETS[s][1]
    P = {i: {k: set(v) for k, v in d.items()} for i, d in json.loads((RK / f"packs_flat61_{s}.json").read_text(encoding="utf-8")).items()}
    for c in ("pack40", "fill61"):
        for r in json.loads((RV / f"run_v9_s55_graph_{c}_{tag}.json").read_text(encoding="utf-8")):
            P[r["id"]][c] = set(r["provided_units"])
    return P


def cmd_candidates(s: str, conf: tuple[str, ...]) -> int:
    import anthropic
    from build_graph import connect
    from retrieve import entry
    client = anthropic.Anthropic()
    qs, packs = load_qs(s), load_packs(s)
    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    U, by_doc = {}, {}
    for doc in corpus["documents"]:
        if doc.get("handmade"):
            continue
        for u in doc.get("units", []):
            U[u["unit_id"]] = (f"{doc.get('law', '')} {doc.get('article', '')} {doc.get('title', '')} {u.get('label', '')}".strip(), u["text"], doc["doc_id"])
            by_doc.setdefault(doc["doc_id"], []).append(u["unit_id"])
    issues = [r for r in csv.DictReader((V2 / f"gold_mismatch_{s}.csv").open(encoding="utf-8-sig"))
              if r["종류"] in ("근거 누락", "조건 불일치") and r["확신"] in conf]
    d = connect()
    try:
        for n, r in enumerate(issues):
            q = qs[r["qid"]]
            near = []
            for u in [r["관련 unit"]] + q["contexts"]:
                if u in U:
                    near += by_doc[U[u][2]][:25]
            hits = [u for u, _ in entry(d, f"{r['기준 답 해당 부분']} {r['설명']}"[:500], None, k=15)]
            r["_cands"] = [u for u in dict.fromkeys(near + hits) if u in U][:45]
            r["_n"] = n
    finally:
        d.close()

    def pick(r):
        q = qs[r["qid"]]
        cands = "\n".join(f"{u} | {U[u][0][:60]} | {U[u][1][:350]}" for u in r["_cands"])
        prompt = PICK.format(question=f"{q.get('background', '')} {q['question']}".strip(), quote=r["기준 답 해당 부분"], explain=r["설명"],
                             gold=" ".join(q["contexts"]), cands=cands)
        for _ in range(3):
            m = client.messages.create(model=MODEL, max_tokens=3000, output_config={"effort": "high"}, messages=[{"role": "user", "content": prompt}])
            g = re.search(r"\{.*\}", "".join(b.text for b in m.content if b.type == "text"), re.S)
            try:
                return json.loads(g.group(0))
            except Exception:
                continue
        return {}
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(pick, issues))
    rows = []
    for r, g in zip(issues, got):
        q, pk = qs[r["qid"]], packs[r["qid"]]
        picks = [p for p in g.get("picks") or [] if p.get("unit_id") in r["_cands"]]
        base = {"qid": r["qid"], "건": r["_n"] + 1, "종류": r["종류"], "확신": r["확신"], "기준 답의 해당 문장": r["기준 답 해당 부분"], "문제 설명": r["설명"],
                "명시 근거(현재 정답)": " ".join(q["contexts"]), "말뭉치": g.get("in_corpus", ""), "메모": g.get("note", "")}
        if not picks:
            rows.append({**base, "후보 unit_id": "", "후보 원문": "", "후보 사유": "", "이미 명시 근거": "", "fill61": "", "pack40": "", "B1 flat 61": "", "범위 없는 flat 61": "", "저자 판정": ""})
        for p in picks:
            u = p["unit_id"]
            rows.append({**base, "후보 unit_id": u, "후보 원문": f"({U[u][0]}) {U[u][1][:400]}", "후보 사유": p.get("why", ""),
                         "이미 명시 근거": "Y" if u in q["contexts"] else "N",
                         "fill61": "Y" if u in pk["fill61"] else "N", "pack40": "Y" if u in pk["pack40"] else "N",
                         "B1 flat 61": "Y" if u in pk["b1_61"] else "N", "범위 없는 flat 61": "Y" if u in pk["noroute61"] else "N", "저자 판정": ""})
    out = V2 / f"needed_gold_candidates_{s}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    withc = {(r["qid"], r["건"]) for r in rows if r["후보 unit_id"]}
    print(f"[{s}] 건 {len(issues)} (확신 {conf}), 후보를 찾은 건 {len(withc)}, 후보 행 {sum(bool(r['후보 unit_id']) for r in rows)}, "
          f"말뭉치: {dict(Counter(r['말뭉치'] for r in {(r['qid'], r['건']): r for r in rows}.values()))}")
    new = [r for r in rows if r["후보 unit_id"] and r["이미 명시 근거"] == "N"]
    uniq = {(r["qid"], r["후보 unit_id"]): r for r in new}.values()
    print(f"  새 후보(문항·unit 중복 제거) {len(uniq)}: fill61 안 {sum(r['fill61'] == 'Y' for r in uniq)}, pack40 안 {sum(r['pack40'] == 'Y' for r in uniq)}, "
          f"B1 flat 61 안 {sum(r['B1 flat 61'] == 'Y' for r in uniq)}, 범위 없는 flat 61 안 {sum(r['범위 없는 flat 61'] == 'Y' for r in uniq)}")
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["packs", "candidates"])
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--conf", default="높음,보통")
    a = ap.parse_args()
    sys.exit(cmd_packs(a.set) if a.cmd == "packs" else cmd_candidates(a.set, tuple(a.conf.split(","))))
