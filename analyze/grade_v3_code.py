#!/usr/bin/env python3
"""채점기 v3 — 코드 검사 (LLM 없음, docs/grader_v3.md 2절).

    python analyze/grade_v3_code.py --run v9_s55_graph_fill61_dev [--set dev]   # 저장된 답변 하나를 검사해 요약 출력
    from analyze.grade_v3_code import code_check, load_points                    # grade_v3.py가 씀

1. 인용: 답변의 [unit_id] → 명시 근거·필요 근거의 재현(맞힌/전체)과 정밀(인용 중 정답 비율), 묶음 밖 인용, 말뭉치에 없는 ID. 동등 근거(gold_equiv)는 따로.
2. 수치·기한: 요점표의 '수치' 값을 (값, 단위)로 정규화해 답변에서 찾는다 → 있음 / 없음 / 같은 단위의 다른 값만 있음(불일치 의심). LLM 판정과 대조하는 신호일 뿐 판정이 아니다.
3. 결론 유형 표기: 꼬리 블록('결론 유형: …')이 있으면 추출.
요점표 고정본의 sha256이 CLAUDE.md 기록과 다르면 멈춘다.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gold_ids import members, tok_hit  # noqa: E402  정답 칸 'a|b' = 둘 중 하나(12-04)

try:  # 모든 모델 호출 기록(12-02): 단계·모델·토큰·시간만, 원문·키는 쓰지 않음
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import rag.calllog as calllog
except Exception:  # 기록기가 없어도 본 작업은 돈다
    calllog = None
V2 = ROOT / "data" / "v2"
ID_RE = re.compile(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]")
SETS = {"dev": "questions_faq.jsonl", "heldout": "questions_heldout.jsonl", "final": "questions_final.jsonl", "cases": "questions_cases.jsonl"}  # final: 12-04 봉인 해제 뒤. 해시는 freeze 뒤 HASHES에 추가(그 전에는 멈춘다)
HASHES = {"points_dev_fixed.csv": "69da41143a6fa507674b986ccf16bb4a331f5bd45142edb417e751d831fd4e01",
          "points_q_dev_fixed.csv": "7b8578f6937cf2ba5ad7c61a0ec4535dd12abf8b0d18b5fdeaf2aa3e638ba428",
          "points_heldout_fixed.csv": "a792d60e8f1bec6716749035854af2365d2ef5f335057422f5ab7e91a15ab4ea",
          "points_q_heldout_fixed.csv": "d2216473da4d817c7809dc97643412df79123a98e1f426a48325469ab416f796",
          "points_final_fixed.csv": "f7b447aa050e75b2b19ad2463d8062b70206c4f34dfbdf40690ee85d5159486b",  # 12-04 저자 검수 반영 고정
          "points_q_final_fixed.csv": "6078cedd519d0b8f48708a82dc918aab074232809c9d5998d07ca4843668a724",
          "points_cases_fixed.csv": "0bc07eccb474392331d2c980dae1ac124b6ec40751bfac52587a0d7d91d110f2",  # 12-05 새 세트 저자 검수 반영 고정
          "points_q_cases_fixed.csv": "d67337e24804105df6ca0cfdb59350b4ca80f7b37d3c6ead2886d76045cb95fd"}

# ---- 수치 정규화 ----
KNUM = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9, "십": 10, "한": 1, "두": 2, "세": 3, "네": 4}
UNIT = r"영업일|개월|주일|일|년|주|회|배|%|퍼센트|프로|만\s*원|천\s*원|원|시간|분의"
NUM_RE = re.compile(rf"(\d[\d,]*(?:\.\d+)?)\s*({UNIT})")
FRAC_RE = re.compile(r"(\d+)\s*분의\s*(\d+)|(\d+)\s*/\s*(\d+)")
UNORM = {"퍼센트": "%", "프로": "%", "주일": "주"}


def _val(x: str) -> float:
    return float(x.replace(",", ""))


def extract_nums(text: str) -> set[tuple[float, str]]:
    """(값, 단위) 집합. '100분의 10'·'1/10' → (10, %), '3만원' → (30000, 원), '일주일' → (1, 주)·(7, 일). 개월과 일은 합치지 않는다."""
    t = text.replace("％", "%")
    out: set[tuple[float, str]] = set()
    for m in FRAC_RE.finditer(t):
        den, num = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        if float(den):
            out.add((round(float(num) / float(den) * 100, 4), "%"))
    for m in NUM_RE.finditer(t):
        v, u = _val(m.group(1)), re.sub(r"\s+", "", m.group(2))
        if u == "분의":
            continue
        if u == "만원":
            v, u = v * 10000, "원"
        elif u == "천원":
            v, u = v * 1000, "원"
        out.add((v, UNORM.get(u, u)))
    if re.search(r"일주일|1주일", t):
        out |= {(7.0, "일"), (1.0, "주")}
    for k, n in KNUM.items():
        if re.search(rf"(?<![가-힣]){k}\s*(달|개월)", t):
            out.add((float(n), "개월"))
    return out


def check_numbers(answer: str, value_field: str) -> dict:
    """요점의 '수치' 한 칸(';'로 여러 값) → {status: 있음|없음|불일치 의심|해당 없음, want, found_same_unit}"""
    want = set()
    for part in value_field.split(";"):
        want |= extract_nums(part)
    if not want:
        return {"status": "해당 없음", "want": [], "other": []}
    have = extract_nums(answer)
    hit = want & have
    if hit == want:
        return {"status": "있음", "want": sorted(want), "other": []}
    miss = want - have
    other = sorted({h for h in have for w in miss if h[1] == w[1]})
    return {"status": "불일치 의심" if other and not hit else ("일부 있음" if hit else "없음"), "want": sorted(want), "other": other}


# ---- 결론 유형 표기 ----
def tail_type(answer: str) -> str:
    m = None
    for m in re.finditer(r"(?m)^\s*[*#>\-\s]*결론\s*유형\s*[:：]\s*\**\s*(확정|조건부|보류)", answer):
        pass
    return m.group(1) if m else ""


# ---- 요점표 ----
def load_points(s: str, check_hash: bool = True) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    P: dict[str, list[dict]] = {}
    for name in (f"points_{s}_fixed.csv", f"points_q_{s}_fixed.csv"):
        if check_hash and hashlib.sha256((V2 / name).read_bytes()).hexdigest() != HASHES.get(name):
            sys.exit(f"[중단] {name}의 해시가 고정본과 다릅니다. freeze_points.py를 다시 돌렸다면 CLAUDE.md와 HASHES를 함께 갱신하십시오.")
    for p in csv.DictReader((V2 / f"points_{s}_fixed.csv").open(encoding="utf-8")):
        P.setdefault(p["qid"], []).append(p)
    Q = {q["qid"]: q for q in csv.DictReader((V2 / f"points_q_{s}_fixed.csv").open(encoding="utf-8"))}
    return P, Q


_EQ = None


def equiv(u: str) -> set[str]:
    global _EQ
    if _EQ is None:
        sys.path.insert(0, str(ROOT / "analyze"))
        from gold_equiv import load_equiv
        _EQ = {}
        for g, es in load_equiv().items():
            for e in es:
                _EQ.setdefault(g, set()).add(e)
                _EQ.setdefault(e, set()).add(g)
    return _EQ.get(u, set())


def code_check(answer: str, points: list[dict], qrow: dict, pack: list[str] | None, valid_ids: set[str]) -> dict:
    cited = list(dict.fromkeys(ID_RE.findall(answer)))
    cs = set(cited)
    out = {"cited": cited, "invalid": sorted(cs - valid_ids),
           "outside_pack": sorted((cs & valid_ids) - set(pack)) if pack is not None else None, "tail_type": tail_type(answer)}
    for key, col in (("explicit", "명시 근거"), ("needed", "필요 근거")):
        gold = qrow[col].split()
        flat = set(members(gold))
        hit = [g for g in gold if tok_hit(g, cs)]
        hit_eq = [g for g in gold if tok_hit(g, cs) or any(equiv(u) & cs for u in members([g]))]
        okc = {c for c in cs if c in flat or equiv(c) & flat}
        out[key] = {"gold": gold, "hit": hit, "recall": f"{len(hit)}/{len(gold)}", "all_cited": len(hit) == len(gold),
                    "all_cited_eq": len(hit_eq) == len(gold), "precision": f"{len(okc)}/{len(cs)}" if cs else "0/0"}
    out["numbers"] = {p["point_id"]: check_numbers(answer, p["수치"]) for p in points if p["수치"] and p["상태"] == "채점"}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", default="dev", choices=list(SETS))
    a = ap.parse_args()
    P, Q = load_points(a.set)
    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    valid = {u["unit_id"] for d in corpus["documents"] for u in d.get("units", [])}
    runs = json.loads((ROOT / "results" / "v2" / f"run_{a.run}.json").read_text(encoding="utf-8"))
    from collections import Counter
    agg = Counter()
    nums = Counter()
    for r in runs:
        raw = (r.get("loop") or {}).get("answers_raw") or []
        c = code_check(r["model_answer"] + ("\n" + raw[-1] if raw else ""), P[r["id"]], Q[r["id"]], r.get("provided_units"), valid)
        agg["명시 근거 전부 인용"] += c["explicit"]["all_cited"]
        agg["명시 근거 전부 인용(동등)"] += c["explicit"]["all_cited_eq"]
        agg["필요 근거 전부 인용"] += c["needed"]["all_cited"]
        agg["묶음 밖 인용 문항"] += bool(c["outside_pack"])
        agg["없는 ID 문항"] += bool(c["invalid"])
        agg["꼬리 결론 유형 있음"] += bool(c["tail_type"])
        nums.update(v["status"] for v in c["numbers"].values())
    print(f"{a.run}: 문항 {len(runs)} |", dict(agg), "| 수치 요점:", dict(nums))
    return 0


if __name__ == "__main__":
    sys.exit(main())
