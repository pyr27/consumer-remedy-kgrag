#!/usr/bin/env python3
"""요점별 근거 칸이 빈 핵심 요점에 AI 초안을 채운 검수 시트를 만든다 (12-04 저자 지시). 고정본(points_dev_fixed.csv)은 건드리지 않는다.

    python analyze/draft_point_evidence.py            # data/v2/points_evidence_draft_dev.csv ('저자 확인 전')

요점마다 한 번 묻는다(문항 단위로 묶어 호출). 모델 = 요점표 초안과 같은 claude-opus-5-5.
후보는 **그 문항의 필요 근거(needed_gold_dev.csv, 저자 승인분 124 기준 — 명시 근거 포함)뿐**이다. 모델은 후보 가운데 그 요점을 직접 뒷받침하는 단위를 고르거나 '없음'을 낸다.
  후보 밖의 ID는 코드가 버린다. 후보가 하나도 그 요점을 뒷받침하지 않으면 빈 칸으로 두고 사유를 적는다(분류 불가로 남는다).
개발 42 전용. 시트의 '저자 판정' 칸은 비워 둔다.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "analyze")]
V2 = ROOT / "data" / "v2"
OUTP = V2 / "points_evidence_draft_dev.csv"

PROMPT = """소비자 상담 문항의 기준 답을 요점으로 나눈 표가 있습니다. 아래 요점들 각각에 대해, [후보 조항] 가운데 그 요점의 내용을 직접 뒷받침하는 조항을 고르십시오.

규칙
1. [후보 조항]에 있는 ID만 고를 수 있습니다. 후보에 없는 조항은 쓰지 않습니다.
2. '직접 뒷받침한다'는 것은 그 조항의 본문만 읽고 요점의 내용(결론·수치·기한·조건)을 말할 수 있다는 뜻입니다. 같은 법의 관련 조항이라는 이유만으로 고르지 마십시오.
3. 요점 하나에 필요한 조항이 둘 이상이면 모두 고릅니다(예: 원칙 조항과 그 수치를 정한 조항).
4. 후보 가운데 뒷받침하는 조항이 없으면 빈 목록으로 두고 why에 이유를 적습니다(예: 기준 답이 조문 없이 한 실무 안내, 후보에 해당 기준표 행이 없음).

[질문]
{question}

[기준 답]
{answer}

[후보 조항]
{cands}

[요점]
{points}

JSON으로만 답하십시오:
{{"points": [{{"point_id": "...", "units": ["후보 ID", ...], "why": "한 문장"}}]}}"""


def main() -> int:
    import anthropic

    import make_points as MP
    from grade_v3_code import load_points
    from rag import calllog
    P, Q = load_points("dev")
    qs = {json.loads(l)["id"]: json.loads(l) for l in (V2 / "questions_faq.jsonl").open(encoding="utf-8") if l.strip()}
    corpus = json.loads((ROOT / "data" / "legal_corpus_v2.json").read_text(encoding="utf-8"))
    U = {u["unit_id"]: u.get("text", "") for d in corpus["documents"] for u in d.get("units", [])}
    need = {}
    with (V2 / "needed_gold_dev.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            need[r["qid"]] = [u for t in r["필요 근거"].split() for u in t.split("|")]
    client = anthropic.Anthropic()
    rows, usage = [], [0, 0]
    for i in sorted(Q):
        todo = [p for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심" and not p["근거 unit_id"].strip()]
        if not todo:
            continue
        cands = [u for u in dict.fromkeys(need[i]) if u in U]
        q = qs[i]
        prompt = PROMPT.format(question=f"{q.get('background', '')} {q['question']}".strip(), answer=q["answer"],
                               cands="\n".join(f"- {u}: {U[u][:500]}" for u in cands) or "(없음)",
                               points="\n".join(f"- {p['point_id']} ({p['유형']}): {p['요점 문장']}" for p in todo))
        with calllog.stage("draft_point_evidence", qid=i):
            got = MP.call(client, prompt)
        usage = [usage[0] + got["usage"][0], usage[1] + got["usage"][1]]
        by = {str(x.get("point_id")): x for x in got["data"].get("points") or []}
        for p in todo:
            x = by.get(p["point_id"], {})
            picked = [u for u in x.get("units") or [] if u in cands]
            dropped = [u for u in x.get("units") or [] if u not in cands]
            rows.append({"qid": i, "point_id": p["point_id"], "유형": p["유형"], "요점 문장": p["요점 문장"], "기준 답의 해당 원문": p["기준 답의 해당 원문"],
                         "근거 unit_id(AI 초안)": " ".join(picked), "초안 조항 본문": " / ".join(f"[{u}] {U[u][:160]}" for u in picked),
                         "AI 사유": str(x.get("why", ""))[:200] + (f" (후보 밖이라 버림: {' '.join(dropped)})" if dropped else ""),
                         "후보(그 문항의 필요 근거)": " ".join(cands), "표시": "저자 확인 전(AI 초안: claude-opus-5-5, 12-04)", "저자 판정(y/n/수정)": "", "저자 수정 근거 unit_id": "", "메모": ""})
        print(f"  {i} 요점 {len(todo)} → 채움 {sum(bool(r['근거 unit_id(AI 초안)']) for r in rows[-len(todo):])}", flush=True)
    with OUTP.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"요점 {len(rows)}개 중 초안이 채워진 것 {sum(bool(r['근거 unit_id(AI 초안)']) for r in rows)} | 토큰 {usage} → {OUTP.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
