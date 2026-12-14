#!/usr/bin/env python3
"""Chainlit 화면 점검·캡처 (11-23). 설치된 Chrome을 헤드리스로 쓴다(playwright, 브라우저 내려받기 없음).

    chainlit run app/app.py --headless --port 8000          # 정상 서버
    NEO4J_URI=bolt://localhost:7999 chainlit run app/app.py --headless --port 8001   # 오류 확인용(일부러 DB 주소를 틀림)
    python app/capture.py [--only welcome,answer,source,oos,error] [--question "..."]

출력: docs/img/*.png, 표준출력에 점검 항목별 결과(O/X).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "docs" / "img"
DISCLAIMER = "법률자문이 아닙니다"


def wait_answer(page, n_before: int = 0, timeout: int = 180) -> tuple[bool, float, int]:
    """답변 완성 = 최종 갱신 때만 붙는 표시('다음 절차' / 범위 밖 '문의처' / 오류 문구)가 나타남.
    (완료, 걸린 초, 중간에 본문 길이가 바뀐 횟수 = 스트리밍 확인용)"""
    t0, last, changes = time.time(), -1, 0
    while time.time() - t0 < timeout:
        txt = page.inner_text("body")
        if len(txt) != last:
            changes += 1
            last = len(txt)
        if any(m in txt for m in ("다음 절차", "문의처:", "문제가 생겼습니다")):
            time.sleep(1)
            return True, time.time() - t0, changes
        time.sleep(0.3)
    return False, time.time() - t0, changes


def ask(page, text: str):
    box = page.locator("#chat-input")
    box.click()
    box.fill(text)
    page.keyboard.press("Enter")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--err-base", default="http://localhost:8001")
    ap.add_argument("--only", default="welcome,answer,source,oos,error")
    ap.add_argument("--starter", default="필라테스 중도 해지 환불")
    ap.add_argument("--oos", default="원룸 월세 계약이 끝나 이사 나가는데 집주인이 벽지가 더러워졌다며 보증금에서 도배비 80만 원을 빼겠다고 합니다. 이게 맞나요?")
    args = ap.parse_args()
    only = set(args.only.split(","))
    IMG.mkdir(parents=True, exist_ok=True)
    checks = []
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        ctx = br.new_context(viewport={"width": 1280, "height": 900}, device_scale_factor=2, locale="ko-KR", color_scheme="light")
        page = ctx.new_page()
        if only & {"welcome", "answer", "source"}:
            page.goto(args.base)
            page.wait_for_selector("#chat-input", timeout=30000)
            time.sleep(2)
            body = page.inner_text("body")
            checks.append(("첫 화면 안내 문구", "안녕하세요" in body and DISCLAIMER in body))
            starters = page.locator("#starters button, #starters [role=button], #starters > div > *")
            n_st = sum(1 for t in ("이어폰", "필라테스", "세탁기", "보험") if t in body)
            checks.append((f"예시 질문 버튼(보이는 것 {n_st}/4)", n_st == 4))
            page.screenshot(path=str(IMG / "01_welcome.png"))
        if only & {"answer", "source"}:
            page.get_by_text(args.starter, exact=False).first.click()
            ok, sec, changes = wait_answer(page, page.inner_text("body").count(DISCLAIMER))
            checks.append((f"답변 완성({sec:.0f}초)", ok))
            checks.append((f"스트리밍(본문 길이 변화 {changes}회)", changes >= 5))
            body = page.inner_text("body")
            checks.append(("꼬리 블록 숨김", "결론 유형:" not in body))
            checks.append(("근거 층위 묶음", "근거 층위" in body and ("법률" in body)))
            checks.append(("절차 안내", "다음 절차" in body and "1372" in body))
            checks.append(("법률자문 아님 고지", body.count(DISCLAIMER) >= 1))
            page.screenshot(path=str(IMG / "02_answer.png"), full_page=True)
            # 마지막 답변 메시지만 따로(보고서 그림용)
            try:
                page.locator("[data-step-type='assistant_message']").last.screenshot(path=str(IMG / "02b_answer_message.png"))
            except Exception:
                pass
        if "source" in only:
            links = page.locator("a.element-link, [class*=element-link]")
            n = links.count()
            opened = False
            if n:
                links.first.click()
                time.sleep(2)
                body = page.inner_text("body")
                opened = True
                page.screenshot(path=str(IMG / "03_source_panel.png"))
            checks.append((f"원문 펼치기(링크 {n}개)", opened))
        if "oos" in only:
            page.goto(args.base)
            page.wait_for_selector("#chat-input", timeout=30000)
            time.sleep(1)
            ask(page, args.oos)
            ok, sec, _ = wait_answer(page, page.inner_text("body").count(DISCLAIMER), timeout=60)
            body = page.inner_text("body")
            checks.append((f"범위 밖 안내({sec:.0f}초)", ok and "문의처" in body and "공식 누리집" in body))
            page.screenshot(path=str(IMG / "04_out_of_scope.png"))
        if "error" in only:
            page.goto(args.err_base)
            page.wait_for_selector("#chat-input", timeout=30000)
            time.sleep(1)
            ask(page, "인터넷으로 산 셔츠를 반품하고 싶어요. 가능한가요?")
            ok, sec, _ = wait_answer(page, 0, timeout=90)
            body = page.inner_text("body")
            checks.append(("오류 메시지", "문제가 생겼습니다" in body and "1372" in body))
            page.screenshot(path=str(IMG / "05_error.png"))
        br.close()
    for name, ok in checks:
        print(f"{'O' if ok else 'X'}  {name}")
    print(f"캡처: {IMG}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
