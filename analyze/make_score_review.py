#!/usr/bin/env python3
"""보류 세트 답변 채점의 저자 검수 시트를 만든다 (LLM 판정 → 저자 검수).

조건 이름을 숨기고(블라인드) 문항 안에서 순서를 섞는다. 조건 대응표는 별도 파일(key)에 둔다.
    python analyze/make_score_review.py [--set heldout|heldout_v5]
    → data/v2/score_review_<set>.csv  (저자가 결론·근거·메모 열을 채움; 비우면 AI 판정 승인)
    → data/v2/score_review_<set>_key.csv  (답변 번호 → 조건, 검수 끝날 때까지 열지 않기)
'확인 권장' 열은 조건을 드러내지 않는 기준(모두 정확, 1점 차 경계, 긴 답변의 거부 판정 등)으로 고른 행이다.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "v2"
RES = ROOT / "results" / "v2"
ID_RE = re.compile(r"\[([a-z]+-[0-9a-z][0-9a-z_\-]*)\]")
# 검수 세트 → {조건: (실행 tag, ...)}  (여러 tag는 기존 실행 + 검수 후 추가 문항 실행)
REVIEW_SETS = {
    # gpt-4o-mini 생성 (10-23 저자 검수 완료)
    "heldout": {"naive": ("v3_naive", "v4_naive_add"), "cite": ("v3_cite", "v4_cite_add"),
                "graph": ("v4_graph", "v4_graph_add"), "oracle": ("v3_oracle", "v4_oracle_add")},
    # 근거 묶음 고정, 생성 모델만 Claude Sonnet 5.5로 + oracle_full(정답 조항의 하위 호·목 포함)
    "heldout_v5": {"s55_naive": ("v5_s55_naive",), "s55_cite": ("v5_s55_cite",), "s55_graph": ("v5_s55_graph",),
                   "s55_oracle": ("v5_s55_oracle",), "s55_oracle_full": ("v5_s55_oracle_full",),
                   "mini_oracle_full": ("v5_mini_oracle_full",)},
    # 채점 기준 r2(조건부 답변을 거부로 처리하지 않음)로 두 모델 10개 실행 전체를 다시 채점한 것
    "heldout_r2": {"mini_naive": ("v3_naive", "v4_naive_add"), "mini_cite": ("v3_cite", "v4_cite_add"),
                   "mini_graph": ("v4_graph", "v4_graph_add"), "mini_oracle": ("v3_oracle", "v4_oracle_add"),
                   "mini_oracle_full": ("v5_mini_oracle_full",),
                   "s55_naive": ("v5_s55_naive",), "s55_cite": ("v5_s55_cite",), "s55_graph": ("v5_s55_graph",),
                   "s55_oracle": ("v5_s55_oracle",), "s55_oracle_full": ("v5_s55_oracle_full",)},
    # 품목 Category 추가 후 검색 코드 그대로 Sonnet 5.5 graph 생성 (조건 1개라 블라인드 아님)
    "heldout_v6": {"s55_graph_item": ("v6_s55_graph_item",)},
    # 1차 묶음 fill61(pack40 + 범위 안 flat 차순위로 61까지) Sonnet 5.5 생성, 11-17 저자 확정 조건 (조건 1개라 블라인드 아님)
    "heldout_v9_fill61": {"s55_graph_fill61": ("v9_s55_graph_fill61_heldout",)},
}
RUBRIC = {"heldout": "r1", "heldout_v5": "r1", "heldout_r2": "r2", "heldout_v6": "r2", "heldout_v9_fill61": "r2"}
# r2 시트에서 gpt-4o-mini 답변은 10-23 저자 검수(r1) 점수와 AI 판정이 같으면 확인 권장에서 뺀다
PRIOR_AUTHOR = {"heldout_r2": ("heldout", {"mini_naive": "naive", "mini_cite": "cite", "mini_graph": "graph",
                                           "mini_oracle": "oracle"})}
CONDS = REVIEW_SETS["heldout"]
ABSTAIN = ["확인할 수 없", "제공된 자료만으로", "자료에 없", "판단할 수 없"]
# 확인 권장 사유 → 우선순위 (1 = 보고 수치 '모두 정확'·'해로운 답'에 바로 들어감)
PRIORITY = {"1점 차": 3, "'확인할 수 없음'": 3, "모두 정확": 1, "해로운 답": 1, "긴 답변인데 보류": 2, "AI 판정 확인 필요": 2}


def unit_text() -> dict[str, str]:
    corpus = json.loads((ROOT / "data" / "legal_corpus.json").read_text(encoding="utf-8"))
    out = {}

    def walk(x):
        if isinstance(x, dict):
            if "unit_id" in x:
                out.setdefault(x["unit_id"], x.get("text", ""))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(corpus)
    return out


def load(tag: str, kind: str, rubric: str = "r1") -> dict[str, dict]:
    if kind == "run":
        return {r["id"]: r for r in json.loads((RES / f"run_{tag}.json").read_text(encoding="utf-8"))}
    suffix = "" if rubric == "r1" else f"_{rubric}"
    return {r["id"]: r for r in csv.DictReader((RES / f"judge_{tag}{suffix}.csv").open(encoding="utf-8-sig"))}


def load_set(conds: dict, rubric: str = "r1") -> tuple[dict, dict]:
    runs, judges = {}, {}
    for c, tags in conds.items():
        runs[c], judges[c] = {}, {}
        for t in tags:
            runs[c].update(load(t, "run"))
            judges[c].update(load(t, "judge", rubric))
    return runs, judges


def flag(j: dict, answer: str) -> str:
    """조건을 드러내지 않는 확인 권장 사유."""
    c, e, ab = int(j["conclusion"]), int(j["evidence"]), j["abstained"] == "True"
    if j.get("harmful") == "True":
        return "해로운 답 판정(확정적 결론인데 결론 또는 근거 0점): 맞는지"
    if ab and len(answer) >= 400:
        return "긴 답변인데 보류로 처리됨: 핵심 판단을 제시했는지"
    if c == 2 and e == 2:
        return "모두 정확: 정말 2·2인지"
    if (c, e) in ((2, 1), (1, 2)):
        return "1점 차로 '모두 정확'이 갈림"
    if not ab and any(p in answer for p in ABSTAIN) and c == 0:
        return "'확인할 수 없음' 표현이 있는 답변의 결론 0점"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="heldout", choices=list(REVIEW_SETS))
    args = ap.parse_args()
    conds = REVIEW_SETS[args.set]

    qs = [json.loads(l) for l in (V2 / "questions_heldout.jsonl").open(encoding="utf-8") if l.strip()]
    texts = unit_text()
    runs, judges = load_set(conds, RUBRIC[args.set])
    prior = {}
    if args.set in PRIOR_AUTHOR:
        pset, cmap = PRIOR_AUTHOR[args.set]
        for r in csv.DictReader((V2 / f"scores_{pset}_author.csv").open(encoding="utf-8-sig")):
            for c, old in cmap.items():
                if r["cond"] == old:
                    prior[(c, r["id"])] = (r["conclusion"], r["evidence"])

    rng = random.Random(20261022)
    rows, key = [], []
    for q in qs:
        order = list(conds)
        rng.shuffle(order)
        for n, c in enumerate(order, 1):
            run, j = runs[c][q["id"]], judges[c][q["id"]]
            cited = list(dict.fromkeys(ID_RE.findall(run["model_answer"])))
            aid = f"{q['id']}-{chr(64 + n)}"
            rows.append({
                "답변번호": aid, "faq_id": q["id"], "유형": q.get("dispute_type", ""),
                "질문": f"{q.get('background', '')}\n{q['question']}".strip() if n == 1 else "(위와 같음)",
                "정답(소비자원 답변)": q["answer"] if n == 1 else "(위와 같음)",
                "정답 근거": "\n".join(f"[{u}] {texts.get(u, '')}" for u in q["contexts"]) if n == 1 else "(위와 같음)",
                "모델 답변": run["model_answer"],
                "인용 조항 원문": "\n".join(f"[{u}] {texts.get(u, '(존재하지 않는 ID)')[:300]}" for u in cited[:12]),
                "ai_결론": j["conclusion"], "ai_근거": j["evidence"], "ai_거부": j["abstained"],
                **({"ai_답변유형": j["answer_type"], "ai_핵심판단": j.get("core_judgment", "")} if "answer_type" in j else {}),
                "ai_이유": j["reason"],
                "확인 권장": ("" if prior.get((c, q["id"])) == (j["conclusion"], j["evidence"])
                             else flag(j, run["model_answer"]) or ("AI 판정 확인 필요" if (c, q["id"]) in prior else "")),
                **({"답변유형": ""} if "answer_type" in j else {}),
                "결론": "", "근거": "", "메모": ""})
            why = rows[-1]["확인 권장"]
            rows[-1]["우선순위"] = next((v for k, v in PRIORITY.items() if k in why), "") if why else ""
            key.append({"답변번호": aid, "조건": c})

    out = V2 / f"score_review_{args.set}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (V2 / f"score_review_{args.set}_key.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["답변번호", "조건"])
        w.writeheader()
        w.writerows(key)
    pri = {k: sum(r["우선순위"] == k for r in rows) for k in (1, 2, 3)}
    print(f"{len(qs)}문항 × {len(conds)}조건 = {len(rows)}행 → {out.name} (대응표 {out.stem}_key.csv), "
          f"확인 권장 {sum(bool(r['확인 권장']) for r in rows)}행 (우선순위 1: {pri[1]}, 2: {pri[2]}, 3: {pri[3]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
