#!/usr/bin/env python3
"""4단계(12-05) 새 평가 세트 수집: 한국소비자원 '품목별 피해구제사례' 게시판(공개 페이지).

    python scripts/collect_kca_cases.py list        # 목록 전부(번호·seq·제목·출처·조회수) + 분류 탭별 목록(seq → 분류) → data/v2/cases_list.json
    python scripts/collect_kca_cases.py detail --n 120   # 번호가 큰 것(최신 등록)부터 n건 상세(수정일·질문·답변) → data/v2/cases_detail.jsonl(이어받기)

목록: POST https://www.kca.go.kr/odr/api/cm/in/exmplPgItem.do (brdId=00000006, dataStts=Y, multiItmSeq=분류 탭 값, pageIndex)
상세: POST https://www.kca.go.kr/odr/cm/cm/boardsDtl.do (brdId=00000006, dataStts=Y, seq) — 사이트에 게시일 칸이 없어 '수정일'을 기록한다.
요청 사이 1.5초 쉬고, 연결이 끊기면 10·20·30·40초 쉬었다 다시 보낸다. 평가 전용 자료 — 말뭉치·프롬프트·공유 저장소에 넣지 않는다.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "v2"
BASE = "https://www.kca.go.kr/odr"
LIST_URL = f"{BASE}/api/cm/in/exmplPgItem.do"
DTL_URL = f"{BASE}/cm/cm/boardsDtl.do"
TABS = {"1": "식품", "2": "보건/의료", "4": "주거/시설", "8": "가전/생활용품", "16": "의류/세탁", "32": "자동차/기계류", "64": "정보통신",
        "128": "금융/보험", "256": "교육/문화", "512": "레저/스포츠", "1024": "관광/운송", "2048": "기타"}


def post(url: str, data: dict) -> str:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(), headers={"User-Agent": "Mozilla/5.0 (research crawler; low rate)"})
    for attempt in range(5):  # 연결이 끊기면 쉬었다가 다시(서버 부담을 줄이려고 간격을 늘린다)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read().decode("utf-8", errors="replace")
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
    time.sleep(1.5)
    return body


ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)


def parse_rows(page: str) -> list[dict]:
    rows = []
    for tr in ROW.findall(page):
        m = re.search(r'fn_view_bbd\((?:&quot;|")(\d+)(?:&quot;|")', tr)
        if not m:
            continue
        tds = [html.unescape(re.sub(r"<[^>]+>", " ", td)).split() for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        tds = [" ".join(t) for t in tds]
        rows.append({"seq": m.group(1), "no": tds[0] if tds else "", "title": tds[1] if len(tds) > 1 else "",
                     "source": tds[2] if len(tds) > 2 else "", "views": tds[3] if len(tds) > 3 else ""})
    return rows


def total_pages(page: str) -> int:
    m = re.search(r"/\s*([\d,]+)\s*페이지", html.unescape(re.sub(r"<[^>]+>", " ", page)))
    return int(m.group(1).replace(",", "")) if m else 1


def list_tab(tab: str) -> list[dict]:
    form = {"brdId": "00000006", "dataStts": "Y", "multiItmSeq": tab, "seq": "", "searchCondition": "0", "searchKeyword": ""}
    first = post(LIST_URL, {**form, "pageIndex": "1"})
    rows, n = parse_rows(first), total_pages(first)
    for p in range(2, n + 1):
        rows += parse_rows(post(LIST_URL, {**form, "pageIndex": str(p)}))
    return rows


def cmd_list() -> None:
    allrows = list_tab("")
    cat = {}
    for tab, name in TABS.items():
        for r in list_tab(tab):
            cat.setdefault(r["seq"], []).append(name)
        print(f"  분류 {name}: 누적 {len(cat)}", flush=True)
    for r in allrows:
        r["category"] = " / ".join(cat.get(r["seq"], []))
    (OUT / "cases_list.json").write_text(json.dumps({"fetched": time.strftime("%Y-%m-%d %H:%M"), "rows": allrows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"목록 {len(allrows)}건 (분류 붙은 것 {sum(bool(r['category']) for r in allrows)})")


def parse_detail(page: str) -> dict:
    body = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", "", page, flags=re.S)
    txt = html.unescape(re.sub(r"<br\s*/?>", "\n", body))
    txt = re.sub(r"<[^>]+>", "\n", txt)
    lines = [l.strip() for l in txt.split("\n")]
    lines = [l for l in lines if l]
    def after(label, stop):
        try:
            i = lines.index(label)
        except ValueError:
            return ""
        out = []
        for l in lines[i + 1:]:
            if l in stop:
                break
            out.append(l)
        return "\n".join(out)
    q = after("질문", {"답변"})
    a = after("답변", {"목록보기"})
    date = after("수정일", {"조회수"}).split("\n")[0]
    return {"modified": date, "question": q, "answer": a}


def cmd_detail(n: int) -> None:
    rows = json.loads((OUT / "cases_list.json").read_text(encoding="utf-8"))["rows"]
    rows.sort(key=lambda r: -int(r["no"]) if r["no"].isdigit() else 0)
    path = OUT / "cases_detail.jsonl"
    have = {json.loads(l)["seq"] for l in path.open(encoding="utf-8")} if path.exists() else set()
    with path.open("a", encoding="utf-8") as f:
        for r in rows[:n]:
            if r["seq"] in have:
                continue
            d = parse_detail(post(DTL_URL, {"brdId": "00000006", "dataStts": "Y", "seq": r["seq"], "pageIndex": "1"}))
            rec = {**r, **d, "url": f"{DTL_URL} (POST brdId=00000006&seq={r['seq']})", "list_url": f"{BASE}/cm/in/exmplPgItem.do"}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"  {r['no']} {r['seq']} {d['modified']} 질문 {len(d['question'])}자 답변 {len(d['answer'])}자", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "detail"])
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    cmd_list() if a.cmd == "list" else cmd_detail(a.n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
