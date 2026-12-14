#!/usr/bin/env python3
"""요점표 검수 반영·고정 (docs/grader_v3.md 1절).

    python analyze/freeze_points.py --set dev [--check]     # --check: 검사만, 고정 파일을 쓰지 않음

입력: data/v2/points_<set>.csv, points_q_<set>.csv (저자가 직접 고친 것)
  - 요점 행: 셀을 직접 고쳐도 되고, '저자 판정'에 x를 쓰면 그 행을 뺀다. 행 추가 가능(point_id는 비워 두면 다시 매김).
  - 문항 행: '저자 수정(결론 유형)'·'저자 수정(조건 목록)'에 값을 쓰면 그 값으로 바꾼다.
검사: 유형·중요도·결론 유형 열거값, '기준 답의 해당 원문'이 기준 답의 부분 문자열(공백 무시), 근거 unit_id가 그 문항 정답 근거 안,
      수치·기한 유형이면 '수치' 있음, 근거 유형은 부수, 문항마다 핵심 요점 1개 이상(절차 안내형 제외).
출력: data/v2/points_<set>_fixed.csv, points_q_<set>_fixed.csv + sha256 (CLAUDE.md에 기록할 값).
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gold_ids import members  # noqa: E402  정답 칸 'a|b'(12-04)
V2 = ROOT / "data" / "v2"
SETS = {"dev": "questions_faq.jsonl", "heldout": "questions_heldout.jsonl", "final": "questions_final.jsonl", "cases": "questions_cases.jsonl"}  # final: 12-04 봉인 해제(저자 승인) 뒤에만
TYPES, IMP, ATYPES = ("결론", "조건", "수치·기한", "근거", "조치"), ("핵심", "부수"), ("확정", "조건부", "보류")


def norm(t):
    return re.sub(r"\s+", "", t or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    qs = {json.loads(l)["id"]: json.loads(l) for l in (V2 / SETS[a.set]).open(encoding="utf-8") if l.strip()}
    rv = "_review" if a.set in ("final", "cases") else ""  # cases(12-05 새 세트)도 검수 시트를 읽는다. 최종 세트는 저자 검수 시트(points_final_review.csv·points_q_final_review.csv)를 읽는다. 초안 points_final.csv는 그대로 둔다
    P = list(csv.DictReader((V2 / f"points_{a.set}{rv}.csv").open(encoding="utf-8-sig")))
    qsrc = V2 / f"points_q_{a.set}.pending.csv"  # 원본이 잠겨 임시 파일에 쓴 경우(apply_points_review_1130.py)
    if not qsrc.exists():
        qsrc = V2 / f"points_q_{a.set}{rv}.csv"
    else:
        print(f"[주의] {qsrc.name} 사용(원본이 잠겨 있었음)")
    Q = list(csv.DictReader(qsrc.open(encoding="utf-8-sig")))
    need = {}
    npath = V2 / f"needed_gold_{a.set}.csv"  # 필요 근거(저자 승인분). 없으면 명시 근거와 같다고 본다
    if npath.exists():
        need = {r["qid"]: r["필요 근거"] for r in csv.DictReader(npath.open(encoding="utf-8-sig"))}
    errs, outP, outQ, n = [], [], [], {}
    for p in P:
        verdict = p.get("저자 판정", "").strip().lower()
        if verdict == "x":
            continue
        hold = verdict == "보류"  # 저자가 나중에 확정 — 고정본에 남기되 채점에서는 제외
        q = qs.get(p["qid"])
        if not q:
            errs.append(f"{p['qid']}: 이 세트에 없는 문항")
            continue
        n[p["qid"]] = n.get(p["qid"], 0) + 1
        pid = p["point_id"] or f"{p['qid']}-p{n[p['qid']]}x"  # point_id는 초안의 것을 유지(뺀 행의 번호는 비워 둠) — 로그·검수 기록과 맞추기 위해
        if p["유형"] not in TYPES:
            errs.append(f"{pid}: 유형 '{p['유형']}'")
        if p["중요도"] not in IMP:
            errs.append(f"{pid}: 중요도 '{p['중요도']}'")
        if p["유형"] == "근거" and p["중요도"] != "부수":
            errs.append(f"{pid}: 근거 유형은 부수여야 함(저자 결정 11-29)")
        if not norm(p["기준 답의 해당 원문"]) or norm(p["기준 답의 해당 원문"]) not in norm(q["answer"]):
            errs.append(f"{pid}: 해당 원문이 기준 답에 없음")
        bad = [u for u in p["근거 unit_id"].split() if u not in members(q["contexts"])]  # 정답 칸 'a|b'는 두 ID 모두 허용(12-04)
        if bad:
            errs.append(f"{pid}: 정답 근거 밖 unit_id {bad}")
        if p["유형"] == "수치·기한" and not p["수치"].strip():
            errs.append(f"{pid}: 수치 값 없음")
        outP.append({"qid": p["qid"], "point_id": p["point_id"] or pid, "유형": p["유형"], "중요도": p["중요도"], "상태": "보류" if hold else "채점",
                     "요점 문장": p["요점 문장"], "수치": p["수치"], "근거 unit_id": p["근거 unit_id"], "판정 메모": p.get("판정 메모", ""),
                     "기준 답의 해당 원문": p["기준 답의 해당 원문"]})
    for q in Q:
        t = q.get("저자 수정(결론 유형)", "").strip() or q["정답 결론 유형"]
        c = q.get("저자 수정(조건 목록)", "").strip() or q["조건 목록"]
        if t not in ATYPES:
            errs.append(f"{q['qid']}: 결론 유형 '{t}'")
        core = sum(p["qid"] == q["qid"] and p["중요도"] == "핵심" and p["상태"] == "채점" for p in outP)
        if core == 0 and q.get("절차 안내형", "N") != "Y":
            errs.append(f"{q['qid']}: 핵심 요점 없음")
        if q.get("절차 안내형", "N") == "Y" and t != "보류":
            errs.append(f"{q['qid']}: 절차 안내형인데 결론 유형이 보류가 아님")
        outQ.append({"qid": q["qid"], "근거 수": q["근거 수"], "정답 결론 유형": t,
                     "완곡 표현으로 확정 처리": q.get("완곡 표현으로 확정 처리", "N") if t == "확정" else "N",
                     "절차 안내형": q.get("절차 안내형", "N"), "조건 목록": c if t == "조건부" else "",
                     "명시 근거": " ".join(qs[q["qid"]]["contexts"]), "필요 근거": need.get(q["qid"], " ".join(qs[q["qid"]]["contexts"])),
                     "요점 수": sum(p["qid"] == q["qid"] and p["상태"] == "채점" for p in outP), "핵심 수": core})
    miss = set(qs) - {q["qid"] for q in outQ}
    if miss:
        errs.append(f"문항 표에 없는 문항 {sorted(miss)}")
    print(f"[{a.set}] 요점 {len(outP)} (뺀 행 {len(P) - len(outP)}), 문항 {len(outQ)}, 문제 {len(errs)}")
    for e in errs:
        print("  -", e)
    if errs or a.check:
        return 1 if errs else 0
    for name, rows in ((f"points_{a.set}_fixed.csv", outP), (f"points_q_{a.set}_fixed.csv", outQ)):
        path = V2 / name
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"  {name} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
