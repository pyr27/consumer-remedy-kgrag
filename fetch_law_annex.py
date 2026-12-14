#!/usr/bin/env python3
"""법령(시행령)의 별표를 법제처 Open API로 받아 코퍼스 문서로 만든다. fetch_corpus.py는 조문만 수집한다.

대상 (2026-11-09 추가)
    consenf-b1  소비자기본법 시행령 [별표 1] 일반적 소비자분쟁해결기준(제8조제2항 관련)
                — 품목별 기준(고시)의 상위 기준: 수리·교환·환급 원칙, 품질보증기간·부품보유기간의 적용.
                소비자원 답변이 "시행령 별표1 일반적 소비자분쟁해결기준에 따라 …"로 자주 인용한다.
                (추가 계기: 최종 테스트셋 정답 검수에서 코퍼스 공백으로 확인. 개발·보류 문항에는 별표1 인용이 없다.)

    unit_id  {prefix}-b{별표번호}-{호}[-{목 순번}]   예: consenf-b1-4 (제4호 머리 문장), consenf-b1-4-1 (제4호 가목)

원문은 고정 폭으로 줄이 꺾여 오고 단어 중간에서도 끊긴다. 줄을 이을 때 띄어쓸지는 Kiwi 띄어쓰기 교정으로 정하고
(이음 지점만 적용, 나머지 띄어쓰기는 원문 그대로), 확인된 오류는 FIXES로 고친다. **추정 복원이며 원문 PDF와 대조하지 않았다.**

사용
    setx LAW_OC <인증키>   (또는 --oc)
    python fetch_law_annex.py            → data/law_annex_corpus.json (merge_corpus.py가 합친다)
    python fetch_law_annex.py --raw raw/consenf_annex_body.txt   # 저장해 둔 응답으로 다시 파싱 (API 호출 없음)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import fetch_corpus as fc  # noqa: E402

OUT = ROOT / "data" / "law_annex_corpus.json"
TARGETS = [{"prefix": "consenf", "law": "소비자기본법 시행령", "annex_no": 1}]
MOK = {ch: i + 1 for i, ch in enumerate("가나다라마바사아자차카타파하")}
HO_RE = re.compile(r"^(\d+)\.\s+")
MOK_RE = re.compile(r"^([가-하])\.\s+")
# Kiwi가 잘못 띄운 이음 (조문 인용, 복합 명사) — 실행 결과를 눈으로 확인해 추가
FIXES = [("제8조제3 항", "제8조제3항"), ("품질 보증기간", "품질보증기간")]


def flat_lines(x) -> list[str]:
    if isinstance(x, str):
        return x.split("\n")
    out: list[str] = []
    for i in x or []:
        out += flat_lines(i)
    return out


def join_wrapped(lines: list[str]) -> list[str]:
    """꺾인 줄을 호·목 단위 문단으로 잇는다. 이음 지점의 띄어쓰기만 Kiwi로 정한다."""
    from kiwipiepy import Kiwi
    kiwi = Kiwi()

    def glue(a: str, b: str) -> str:
        pa, pb = a[-12:], b[:12]
        fixed = kiwi.space(pa + pb, reset_whitespace=False)
        need, seen = len(pa.replace(" ", "")), 0
        for i, ch in enumerate(fixed):
            if ch != " ":
                seen += 1
                if seen == need:
                    return a + (" " if i + 1 < len(fixed) and fixed[i + 1] == " " else "") + b
        return a + b

    paras: list[str] = []
    for ln in (l.strip() for l in lines):
        if not ln:
            continue
        if HO_RE.match(ln) or MOK_RE.match(ln) or not paras:
            paras.append(ln)
        else:
            paras[-1] = glue(paras[-1], ln)
    for old, new in FIXES:
        paras = [p.replace(old, new) for p in paras]
    return paras


def parse_annex(prefix: str, law: str, annex: dict) -> dict:
    no = str(annex.get("별표번호") or "").lstrip("0") or "0"
    doc_id = f"{prefix}-b{no}"
    title = (annex.get("별표제목") or "").strip()
    paras = join_wrapped(flat_lines(annex.get("별표내용")))
    units, ho = [], None
    for p in paras:
        if m := HO_RE.match(p):
            ho = m.group(1)
            units.append({"unit_id": f"{doc_id}-{ho}", "label": f"제{ho}호", "text": p[m.end():].strip()})
        elif (m := MOK_RE.match(p)) and ho:
            units.append({"unit_id": f"{doc_id}-{ho}-{MOK[m.group(1)]}", "label": f"제{ho}호 {m.group(1)}목",
                          "text": p[m.end():].strip()})
        # 호가 시작되기 전의 줄(■ 법령명, 별표 제목)은 버린다
    return {"doc_id": doc_id, "law": law, "article": f"[별표 {no}]", "title": title, "units": units,
            "pdf": annex.get("별표서식PDF파일링크", "")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oc", default=os.getenv("LAW_OC"))
    ap.add_argument("--raw", help="저장해 둔 본문 응답(raw/*_body.txt)으로 파싱만")
    args = ap.parse_args()
    raw_dir = ROOT / "raw"
    raw_dir.mkdir(exist_ok=True)
    docs = []
    for t in TARGETS:
        if args.raw:
            text = Path(args.raw).read_text(encoding="utf-8")
            body = json.loads(text[text.index("{"):])
        else:
            if not args.oc:
                print("LAW_OC 환경변수 또는 --oc 를 지정하세요.", file=sys.stderr)
                return 1
            ident = fc.search_law(args.oc, t["law"], "law", raw_dir, f"{t['prefix']}_annex", verbose=False)
            if not ident:
                return 1
            body = fc.fetch_law_body(args.oc, "law", ident, raw_dir, f"{t['prefix']}_annex")
        root = body.get("법령", body)
        annexes = (root.get("별표") or {}).get("별표단위") or []
        annexes = annexes if isinstance(annexes, list) else [annexes]
        pick = [a for a in annexes if a.get("별표구분") == "별표" and int(a.get("별표번호") or 0) == t["annex_no"]]
        if not pick:
            print(f"[오류] {t['law']} 별표 {t['annex_no']}를 찾지 못함", file=sys.stderr)
            return 1
        doc = parse_annex(t["prefix"], t["law"], pick[0])
        doc["effective"] = str(root.get("기본정보", {}).get("시행일자", ""))
        docs.append(doc)
        print(f"{doc['doc_id']} {doc['title']}: 단위 {len(doc['units'])}개 (시행 {doc['effective']})")
    OUT.write_text(json.dumps({"_note": "법령 별표 (fetch_law_annex.py). 줄 이음 띄어쓰기는 추정 복원.", "documents": docs},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
