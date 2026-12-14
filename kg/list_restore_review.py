#!/usr/bin/env python3
"""별표 복원에서 파서가 '검토'로 표시한 단위를 표·사유별로 정리한다 (LLM 호출 없음, 평가 문항 미사용).

    python kg/list_restore_review.py

출력: data/stdg_restore_review.csv(검토 단위 전부 + 원문 줄), docs/stdg_restore_review.md(표·사유별 집계 + 대표 예 10개).
대표 예는 사유마다 고르게(단위가 많은 사유부터 차례로 돌며) 서로 다른 표에서 뽑는다 — 시드 없음, 원문 줄 순서로 결정적.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kg"))
from restore_annex import load_lines  # noqa: E402

WHY = {"해결기준 줄이 어긋남(추정 연결)": "해결기준의 시작 줄이 어느 분쟁유형 줄 범위에도 들지 않아, 줄이 가장 많이 겹치는 항목·가까운 항목에 붙였다. 짝이 틀렸을 수 있다.",
       "표 구조 예외": "칸 수가 3이 아니거나 머리행·셀 경계가 일반 표와 달라 일반 규칙이 아닌 예외 처리로 읽었다.",
       "긴 글을 나눔": "표 안팎의 긴 글을 길이 때문에 여러 단위로 나눴다. 문단 경계가 뜻의 경계와 다를 수 있다.",
       "안쪽 표": "셀 안에 작은 표(감가율·요율표 등)가 있어 줄 단위 글로 옮겼다. 열 맞춤이 사라져 값과 머리가 어긋나 보일 수 있다.",
       "해결기준 없는 분쟁유형": "분쟁유형 항목에 붙은 해결기준이 없다(상위 제목이거나, 기준이 다른 항목에 붙었을 수 있다)."}


def main() -> int:
    _, lines = load_lines()
    with (ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig") as f:
        m = list(csv.DictReader(f))
    rv = [r for r in m if r["파서 신뢰도"] != "높음"]
    for r in rv:
        a, b = int(r["원문 줄 시작"]), int(r["원문 줄 끝"])
        r["원문 줄"] = "\n".join(l["text"] for l in lines[a:b + 1])
    fields = ["new_id", "종류", "label", "업종(표 제목)", "사유", "분쟁유형", "해결기준", "비고·글", "원문 줄 시작", "원문 줄 끝", "원문 줄", "old_ids", "저자 판정(y/n)", "메모"]
    with (ROOT / "data" / "stdg_restore_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rv)
    by_reason = Counter()
    for r in rv:
        for s in r["사유"].split("; "):
            by_reason[s] += 1
    by_table = defaultdict(Counter)
    total = Counter(r["label"] for r in m)
    for r in rv:
        for s in r["사유"].split("; "):
            by_table[r["label"]][s] += 1
    n_units = {t: sum(1 for r in rv if r["label"] == t) for t in by_table}
    reasons = [s for s, _ in by_reason.most_common()]
    out = ["# 별표 Ⅱ 복원 — 파서 '검토' 단위 목록 (11-30)", "",
           f"AI 파서(`kg/restore_annex.py`)가 스스로 '검토'로 표시한 단위 **{len(rv)}개**(전체 {len(m)}개의 {len(rv) / len(m):.1%})를 정리한 것이다. "
           f"표시는 파서 규칙이 예외 경로를 탔다는 뜻이지 틀렸다는 판정이 아니고, '높음' 표시가 맞다는 보장도 아니다(짝 맞음은 표본 대조 시트로 본다). "
           f"전체 목록과 원문 줄은 `data/stdg_restore_review.csv`(만드는 법 `python kg/list_restore_review.py`).", "",
           "## 사유별", "", "| 사유 | 단위 수 | 뜻 |", "|---|---|---|"]
    out += [f"| {s} | {by_reason[s]} | {WHY.get(s, '')} |" for s in reasons]
    out += ["", f"한 단위에 사유가 둘인 경우가 있어 합계({sum(by_reason.values())})는 단위 수({len(rv)})보다 크다.", "",
            f"## 표(품목)별 — {len(by_table)}개 표", "", "| 표(label) | 검토 / 그 표의 단위 | " + " | ".join(reasons) + " |", "|---|---|" + "---|" * len(reasons)]
    for t in sorted(by_table, key=lambda t: -n_units[t]):
        out.append(f"| {t} | {n_units[t]} / {total[t]} | " + " | ".join(str(by_table[t][s] or "") for s in reasons) + " |")
    out += ["", "## 대표 예 10개", "", "사유마다 고르게, 서로 다른 표에서 뽑았다(원문 줄 순서, 무작위 아님). 왼쪽이 고시 원문 줄, 오른쪽이 복원 단위다.", ""]
    picked, used = [], set()
    pools = {s: [r for r in rv if r["사유"].split("; ")[0] == s] for s in reasons}
    while len(picked) < 10:
        before = len(picked)
        for s in reasons:
            c = next((r for r in pools[s] if r["label"] not in used and r not in picked and len(r["원문 줄"]) < 2500), None)
            if c and len(picked) < 10:
                picked.append(c)
                used.add(c["label"])
        if len(picked) == before:
            break
    for n, r in enumerate(picked, 1):
        body = f"{r['분쟁유형']} → {r['해결기준']}" + (f" (비고: {r['비고·글']})" if r["비고·글"] else "") if r["종류"] == "기준 행" else r["비고·글"]
        out += [f"### 예 {n}. {r['new_id']} — {r['사유']}", "", f"- 표: {r['label']} / 종류: {r['종류']} / 원문 줄 {r['원문 줄 시작']}~{r['원문 줄 끝']}", "",
                "원문:", "```", r["원문 줄"], "```", "복원 단위:", "```", body, "```", ""]
    (ROOT / "docs" / "stdg_restore_review.md").write_text("\n".join(out), encoding="utf-8")
    print(f"검토 {len(rv)} / 전체 {len(m)}, 표 {len(by_table)}, 사유 {dict(by_reason)}, 대표 예 {len(picked)}: {[r['new_id'] for r in picked]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
