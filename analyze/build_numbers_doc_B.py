#!/usr/bin/env python3
"""docs/analysis_paper_numbers_B.md 조립(12-12). 모델 호출 없음.
= results/paper/_head_B.md(손으로 쓴 요약) + paper_analysis_B.md(자동 표) + paper_tables_final_B.md(최종 48 대응표 기준 내용+근거) + judge_compare_B_C2.md.
먼저: PAPER_JUDGE=B python analyze/paper_analysis.py; python analyze/paper_tables_final.py --judge B --out results/paper/paper_tables_final_B.md; python analyze/judge_compare_b_c2.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results" / "paper"


def body(name, skip):
    return re.sub(r"(?m)^(#{2,3}) ", lambda m: m.group(1) + "# ", "\n".join((R / name).read_text(encoding="utf-8").splitlines()[skip:])).strip()


out = (R / "_head_B.md").read_text(encoding="utf-8").rstrip() + "\n\n## 자동 생성 표\n\n" + body("paper_analysis_B.md", 3) \
    + "\n\n## 최종 48 보고서용 표 — 별표 Ⅱ 대응표 기준 '내용+근거' (analyze/paper_tables_final.py --judge B)\n\n" + body("paper_tables_final_B.md", 2) \
    + "\n\n## B 대 C2 비교 (analyze/judge_compare_b_c2.py)\n\n" + body("judge_compare_B_C2.md", 2) + "\n"
(ROOT / "docs" / "analysis_paper_numbers_B.md").write_text(out, encoding="utf-8")
print(len(out.splitlines()), "lines")
