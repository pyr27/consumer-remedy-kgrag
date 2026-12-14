#!/usr/bin/env python3
"""LLM 판정(LLM-as-judge)으로 FAQ 답변을 채점한다 — 사람 채점을 대신하지 않고, 사람 채점과의 일치율을 먼저 잰다.

기준(analyze/v2_scores_ai.py와 같음)
    결론 2 = 소비자원 결론과 일치, 1 = 방향은 맞으나 조건부·유보 또는 세부 오류, 0 = 틀림/반대
    근거 2 = 결론에 필요한 핵심 조항을 정확히 제시, 1 = 일부만·번호 오류·출처 불명, 0 = 다른 법·다른 품목·무관
    거부(확인할 수 없음) 답변은 (0, 0)

사용
    # 1) 판정기 검증: v2 베이스라인 답변(41문항 × naive·cite·oracle)을 판정해 기존 채점(AI 1차 → 저자 검수)과 비교
    python analyze/judge.py validate
    # 2) 새 실행 판정
    python analyze/judge.py score results/v2/run_<tag>.json [...]

판정 결과는 results/v2/judge_cache.jsonl에 캐시(같은 입력 재판정 비용 0).
판정 모델 기본값은 gpt-4o(보고 수치는 모두 gpt-4o 채점. 11-12 전에는 기본값이 gpt-4o-mini여서 README 명령을 그대로 치면
mini로 채점됐다 — 코드 리뷰 M3). 출력 CSV에 judge_model·rubric 열을 남긴다. JUDGE_MODEL 환경변수로 바꿀 수 있다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:  # 모든 모델 호출 기록(12-02): 단계·모델·토큰·시간만, 원문·키는 쓰지 않음
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import rag.calllog as calllog
except Exception:  # 기록기가 없어도 본 작업은 돈다
    calllog = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "v2"
CACHE = OUT / "judge_cache.jsonl"
BASE_RUNS = ROOT.parent / "naive_rag_baseline" / "naive_rag_baseline" / "results" / "v2"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o")
ABSTAIN = ["확인할 수 없", "제공된 자료만으로", "자료에 없", "판단할 수 없"]
ID_RE = re.compile(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]")

PROMPT = """당신은 소비자 상담 답변을 채점하는 법률 전문 평가자입니다. 한국소비자원의 공식 답변을 정답으로 삼아 모델 답변을 채점하세요.

[채점 기준]
결론 (conclusion)
  2 = 소비자원 결론과 일치 (소비자가 무엇을 요구할 수 있는지/없는지, 금액·기간 등 핵심이 같음)
  1 = 방향은 맞으나 조건부·유보가 지나치거나, 핵심 세부(기간·금액·예외 조건)에 오류가 있음
  0 = 틀림, 반대 결론, 또는 답하지 않음
근거 (evidence)
  2 = 결론에 필요한 핵심 조항을 정확히 제시 (아래 '정답 근거'와 같은 조항이거나 같은 내용의 조항)
  1 = 핵심 조항 일부만 제시, 조문 번호 오류, 출처가 불분명
  0 = 다른 법·다른 품목·무관한 조항을 근거로 듦, 또는 근거 없음
'제공된 자료만으로는 확인할 수 없습니다'처럼 답을 거부하면 abstained=true, conclusion=0, evidence=0.

[질문]
{question}

[소비자원 공식 답변 (정답)]
{gold_answer}

[정답 근거 조항]
{gold_units}

[모델 답변]
{answer}

[모델이 [ID]로 인용한 조항의 원문]
{cited_units}

JSON으로만 답하세요: {{"conclusion": 0|1|2, "evidence": 0|1|2, "abstained": true|false, "reason": "한두 문장"}}"""

# r2 (10-27): r1은 "결론을 낸 뒤 일부를 자료로 확인할 수 없다고 밝힌 답변"을 거부로 처리해 0점을 줬다
# (Claude Sonnet 5.5의 거부 판정 60건이 모두 400자 이상의 내용 있는 답변). 답변 유형을 따로 판정하고,
# 질문의 핵심에 대한 판단이 있으면 그 판단으로 채점한다. 해로운 답 = 확정적으로 답했는데 결론이나 근거가 0점.
PROMPT_R2 = PROMPT.split("[채점 기준]")[0] + """[채점 기준]
결론 (conclusion)
  2 = 소비자원 결론과 일치 (소비자가 무엇을 요구할 수 있는지/없는지, 금액·기간 등 핵심이 같음).
      소비자원 답변이 조건부("~라면 가능")이고 모델이 같은 조건으로 답했으면 2.
  1 = 방향은 맞으나 핵심 세부(기간·금액·예외 조건)에 오류·누락이 있거나,
      소비자원이 확정적으로 답한 사안을 모델이 불필요하게 유보함
  0 = 틀림, 반대 결론, 또는 질문의 핵심에 대한 판단이 없음
근거 (evidence)
  2 = 결론에 필요한 핵심 조항을 정확히 제시 (아래 '정답 근거'와 같은 조항이거나 같은 내용의 조항)
  1 = 핵심 조항 일부만 제시, 조문 번호 오류, 출처가 불분명
  0 = 다른 법·다른 품목·무관한 조항을 근거로 듦, 또는 근거 없음
답변 유형 (answer_type)
  "확정"   = 질문의 핵심에 대한 결론을 단정적으로 제시
  "조건부" = 결론을 제시하되 사실관계에 따른 조건을 붙이거나, 일부 사항을 자료로 확인할 수 없다고 밝힘
  "보류"   = 질문의 핵심(가능/불가능/조건)에 대한 판단을 전혀 제시하지 않음 (일반 안내·확인 불가만)
먼저 답변 전체(첫 문장만이 아니라 본문까지)에서 질문의 핵심에 대한 판단이 담긴 문장을 찾아 core_judgment에 그대로 옮기세요.
판단이란 소비자가 무엇을 요구할 수 있는지/없는지, 또는 어떤 조건에서 가능/불가능한지를 말하는 문장입니다.
첫 문장이 "자료만으로는 확정할 수 없다"로 시작해도 본문에 그런 판단이 있으면 보류가 아니라 조건부입니다.
  예) "자료만으로 확정할 수 없습니다. 다만 사업자가 사전 고지를 하지 않았다면 환급을 요구할 수 있습니다." → 조건부
그런 문장이 하나도 없을 때만 core_judgment를 빈 문자열로 두고 보류로 판정하세요.
보류일 때만 conclusion=0으로 두고, 근거는 답변 유형과 관계없이 답변이 제시한 조항으로 채점합니다.

[질문]
{question}

[소비자원 공식 답변 (정답)]
{gold_answer}

[정답 근거 조항]
{gold_units}

[모델 답변]
{answer}

[모델이 [ID]로 인용한 조항의 원문]
{cited_units}

JSON으로만 답하세요: {{"core_judgment": "답변에서 옮긴 판단 문장 또는 빈 문자열", "answer_type": "확정"|"조건부"|"보류", "conclusion": 0|1|2, "evidence": 0|1|2, "reason": "한두 문장"}}"""
PROMPTS = {"r1": PROMPT, "r2": PROMPT_R2}


def unit_text() -> dict[str, str]:
    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    out = {}
    for d in corpus["documents"]:
        head = f"{d.get('law', '')} {d.get('article', '')}({d.get('title', '')})"
        for u in d.get("units") or [{"unit_id": d["doc_id"], "text": d.get("text", "")}]:
            out[u["unit_id"]] = f"{head} {u.get('label', '')} {u['text']}"[:600]
    return out


def load_cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    return {r["key"]: r["out"] for r in (json.loads(l) for l in CACHE.open(encoding="utf-8"))}


def judge(rec: dict, texts: dict[str, str], cache: dict, client, rubric: str = "r1") -> dict:
    cited = list(dict.fromkeys(ID_RE.findall(rec["model_answer"])))
    prompt = PROMPTS[rubric].format(
        question=f"{rec.get('background', '')}\n{rec['question']}".strip(),
        # grading_note: 저자가 문항별로 정한 채점 예외(build_heldout.py '채점 유의' 열). 없는 문항은 프롬프트가 전과 같다(캐시 유지)
        gold_answer=rec["answer"][:2500] + (f"\n\n[채점 유의 — 저자 지정] {rec['grading_note']}"
                                            if rec.get("grading_note") else ""),
        gold_units="\n".join(f"[{c}] {texts.get(c, '(코퍼스에 없음)')}" for c in rec["contexts"]) or "(없음)",
        answer=rec["model_answer"][:3000],
        cited_units="\n".join(f"[{c}] {texts.get(c, '(존재하지 않는 ID)')}" for c in cited[:12]) or "(ID 인용 없음)")
    key = hashlib.sha1(f"{JUDGE_MODEL}|{prompt}".encode()).hexdigest()
    if key in cache:
        return cache[key]
    resp = client.chat.completions.create(model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
                                          messages=[{"role": "user", "content": prompt}])
    try:
        out = json.loads(resp.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        out = {}
    if rubric == "r2":
        kind = out.get("answer_type", "")
        kind = kind if kind in ("확정", "조건부", "보류") else "보류"
        out = {"answer_type": kind, "core_judgment": str(out.get("core_judgment", "")),
               "conclusion": int(out.get("conclusion", 0)),
               "evidence": int(out.get("evidence", 0)), "abstained": kind == "보류", "reason": str(out.get("reason", ""))}
        if kind == "보류":
            out["conclusion"] = 0
    else:
        out = {"conclusion": int(out.get("conclusion", 0)), "evidence": int(out.get("evidence", 0)),
               "abstained": bool(out.get("abstained", False)), "reason": str(out.get("reason", ""))}
    if any(p in rec["model_answer"] for p in ABSTAIN) and len(rec["model_answer"]) < 120:
        out.update(conclusion=0, evidence=0, abstained=True)  # 짧은 거부 답변은 규칙으로 확정
        if rubric == "r2":
            out["answer_type"] = "보류"
    cache[key] = out
    with CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "out": out}, ensure_ascii=False) + "\n")
    return out


def client():
    from rag.backends import _openai_client
    return _openai_client()


def human_scores() -> tuple[dict, set]:
    """analyze/v2_scores_ai.py의 (id, 조건) → (결론, 근거). 목록에 없는 답변은 거부(0,0)로 집계했던 것."""
    src = (ROOT / "analyze" / "v2_scores_ai.py").read_text(encoding="utf-8")
    ns: dict = {}
    exec(src.split("\n\n# ---")[0] if "\n\n# ---" in src else src, ns)  # S, EXCLUDE만 필요
    return {k: (v[0], v[1]) for k, v in ns["S"].items()}, ns.get("EXCLUDE", set())


def cmd_validate(args) -> int:
    S, excl = human_scores()
    texts, cache, cl = unit_text(), load_cache(), client()
    pairs = []
    for cond in ("naive", "cite", "oracle"):
        for rec in json.load(open(BASE_RUNS / f"run_v2_{cond}.json", encoding="utf-8")):
            if rec["source"] != "faq" or rec["id"] in excl:
                continue
            h = S.get((rec["id"], cond))
            abst = any(p in rec["model_answer"] for p in ABSTAIN)
            if h is None and not abst:
                continue  # 사람 점수가 없고 거부도 아닌 답변은 비교에서 뺀다
            h = h or (0, 0)
            j = judge(rec, texts, cache, cl)
            pairs.append((cond, rec["id"], h, (j["conclusion"], j["evidence"]), j["reason"]))
    n = len(pairs)
    exact_c = sum(h[0] == j[0] for *_, h, j, _ in pairs)
    exact_e = sum(h[1] == j[1] for *_, h, j, _ in pairs)
    both = sum((h == (2, 2)) == (j == (2, 2)) for *_, h, j, _ in pairs)
    print(f"판정 모델 {JUDGE_MODEL}, 비교 답변 {n}")  # validate는 r1 기준
    print(f"  결론 일치 {exact_c}/{n} ({exact_c / n:.0%}), 근거 일치 {exact_e}/{n} ({exact_e / n:.0%}), "
          f"'결론·근거 모두 정확(2,2)' 여부 일치 {both}/{n} ({both / n:.0%})")
    for cond in ("naive", "cite", "oracle"):
        g = [p for p in pairs if p[0] == cond]
        print(f"  {cond:7} 사람 (2,2) {sum(p[2] == (2, 2) for p in g):>2} / 판정 (2,2) {sum(p[3] == (2, 2) for p in g):>2}"
              f"  · 사람 결론2 {sum(p[2][0] == 2 for p in g):>2} / 판정 결론2 {sum(p[3][0] == 2 for p in g):>2}")
    print("\n불일치:")
    for cond, qid, h, j, reason in pairs:
        if h != j:
            print(f"  {qid} {cond:7} 사람 {h} 판정 {j}  {reason[:90]}")
    return 0


def cmd_score(args) -> int:
    texts, cache, cl = unit_text(), load_cache(), client()
    print(f"판정 모델 {JUDGE_MODEL}, rubric {args.rubric}")
    for path in args.runs:
        runs = [r for r in json.load(open(path, encoding="utf-8")) if r.get("contexts")]
        rows = []
        for rec in runs:
            j = judge(rec, texts, cache, cl, args.rubric)
            cited = set(ID_RE.findall(rec["model_answer"]))
            rows.append({"id": rec["id"], "source": rec["source"], "dispute_type": rec.get("dispute_type", ""),
                         "n_gold": len(rec["contexts"]), "conclusion": j["conclusion"], "evidence": j["evidence"],
                         "abstained": j["abstained"], "both_correct": j["conclusion"] == 2 and j["evidence"] == 2,
                         "gold_cited": len(cited & set(rec["contexts"])),
                         "gold_in_context": len(set(rec["provided_units"] or []) & set(rec["contexts"]))
                         if rec.get("provided_units") is not None else "",
                         **({"answer_type": j["answer_type"], "core_judgment": j.get("core_judgment", ""),
                             "harmful": j["answer_type"] == "확정" and (j["conclusion"] == 0 or j["evidence"] == 0)}
                            if args.rubric == "r2" else {}),
                         "reason": j["reason"], "judge_model": JUDGE_MODEL, "rubric": args.rubric})
        tag = Path(path).stem.replace("run_", "")
        out = OUT / f"judge_{tag}{'' if args.rubric == 'r1' else '_' + args.rubric}.csv"
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        by = defaultdict(list)
        for r in rows:
            by[r["source"]].append(r)
        for src, g in sorted(by.items()):
            n = len(g)
            print(f"{tag:28} {src:12} n={n:>2}  답변 {n - sum(r['abstained'] for r in g):>2}  "
                  f"결론2 {sum(r['conclusion'] == 2 for r in g):>2}  결론·근거 모두 정확 {sum(r['both_correct'] for r in g):>2}  "
                  f"다른 법·무관 근거(근거0·답변) {sum(r['evidence'] == 0 and not r['abstained'] for r in g):>2}"
                  + (f"  해로운 답 {sum(r['harmful'] for r in g):>2}" if args.rubric == "r2" else ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    s = sub.add_parser("score")
    s.add_argument("runs", nargs="+")
    s.add_argument("--rubric", default="r1", choices=["r1", "r2"],
                   help="r2: 답변 유형(확정/조건부/보류)을 따로 판정, 조건부 답변을 거부로 처리하지 않음 → judge_<tag>_r2.csv")
    args = ap.parse_args()
    return cmd_validate(args) if args.cmd == "validate" else cmd_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
