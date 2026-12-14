#!/usr/bin/env python3
"""4단계(12-05) 새 평가 세트: 수집한 피해구제사례에서 30건을 고르고 검수 시트·문항 파일을 만든다.

    python scripts/build_cases.py          # → data/v2/cases_review.csv(저자 검수), data/v2/questions_cases.jsonl(초안), data/v2/cases_excluded.csv

선정 규칙(docs/cases_v1.md):
  ① 게시판 번호가 큰 것부터(사이트에 게시일이 없어 등록 순서로 대신함).
  ② 제목·질문에 쟁점 낱말(환불·환급·위약금·청약철회·철회·해지·해제·반품·취소·반환)이 있고, 소비자가 대금 환급·위약금 감면·청약철회·계약 해제·해지·취소를 요구하는 사안.
  ③ FAQ 모집단(kca_cite_all.csv 1,332문항)과 같은 사안이면 뺀다 — 임베딩 상위 3개·글자 3-gram 상위 1개를 Claude Code가 보고 판단.
  ④ 같은 품목 최대 3건(품목은 Claude Code 분류).
정답 칸: '정답(처리 결과·판단 이유)' = 답변에서 ※ 뒤의 법령 원문 인용을 뺀 부분. 명시 근거 = 답변이 조·항 또는 기준 행까지 특정해 인용한 것 중 말뭉치에 있는 단위(v2 ID, Claude Code 대응).
모두 AI(Claude Code) 초안 — 저자 검수 전. 결과 누출 점검 열은 gpt-4o — 질문에서 결과를 드러내는 구절을 글자 그대로 옮기게 하고, 그 구절이 질문에 실제로 있을 때만 '있음'.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "v2"
sys.path[:0] = [str(ROOT), str(ROOT / "kg")]

# 번호: (품목, 쟁점, 명시 근거(v2 ID), 코퍼스 밖·법 이름만 언급, 메모)
SEL = {
    "704": ("상조(가전 결합)", "계약해지", [], "", "답변이 조문을 인용하지 않음"),
    "702": ("법률서비스(위임계약)", "계약해지·환급", [], "민법 제680·681·686·689조(코퍼스 밖)", ""),
    "697": ("테마파크 입장권(해외, 플랫폼)", "환급", [], "", "정보제공의무 판단, 조문 인용 없음"),
    "694": ("국외여행", "계약해제·손해액", [], "민법 제674조의3, 국외여행표준약관 제16조(코퍼스 밖)", ""),
    "693": ("항공권(여행사)", "취소·환급", [], "공정위 불공정약관 시정권고(코퍼스 밖)", ""),
    "692": ("항공권(항공사 직접)", "청약철회·취소수수료", ["ecom-17-1-1"], "판례 2018나29442, 공정위 판단(코퍼스 밖)", "FAQ kca_1229(여행사 구매·50일 전)와 쟁점 비슷 — 같은 사안인지 저자 판단"),
    "690": ("건강기능식품", "청약철회", ["ecom-17-1", "ecom-17-2-1", "ecom-17-6"], "", "답변의 '포장 등을 훼손한 경우'는 제17조 제2항 제1호 단서"),
    "688": ("모바일 게임", "환급(의사 없는 결제)", ["ecom-17-2-5"], "", ""),
    "687": ("이동통신", "계약해지·위약금", ["stdr-item-06-05-r03", "stdr-item-06-05-r04", "stdr-item-06-05-r05"], "", "FAQ kca_0829(개통 직후 통화품질)와 다른 사실(이사 후)"),
    "685": ("노트북(주문 사양)", "청약철회", ["ecom-17-1", "enf-21"], "", "FAQ kca_0343(수령 전 청약철회)과 비슷하나 주문 제작(CTO) 제한이 쟁점"),
    "684": ("전자책", "환급", ["ecom-17-2-5"], "", ""),
    "683": ("스터디카페", "계약해지·환급", [], "방문판매법 계속거래(조 미특정)", ""),
    "682": ("학원(자격증)", "계약해제·환급", [], "학원법 시행령(코퍼스 밖)", ""),
    "671": ("체육시설(헬스장)", "중도해지·환급", [], "체육시설법 제27조, 상법 제44조(코퍼스 밖)", ""),
    "670": ("체육시설(헬스장)", "환급(폐업)", ["inst-16-1"], "", ""),
    "669": ("체육시설(필라테스)", "계약해지·환급", ["door-2-10", "door-31"], "", ""),
    "667": ("결혼준비대행", "청약철회·계약금", ["door-8-1-1"], "", ""),
    "661": ("영화관람", "취소·환급", ["stdr-item-08-02-r01", "stdr-item-08-02-r02", "stdr-item-08-02-r03"], "영화관람 표준약관 제3조(코퍼스 밖)", ""),
    "659": ("안마의자 렌탈", "계약해지·위약금", ["stdr-item-11-02-r06"], "", ""),
    "654": ("국외여행", "계약해제·취소수수료", ["stdr-item-13-04-r08", "stdr-item-13-04-r09", "stdr-item-13-04-r10", "stdr-item-13-04-r11", "stdr-item-13-04-r12"], "국외여행표준약관(코퍼스 밖)", "기준 행 중 당일 통보(50%) 행은 v2 단위에서 찾지 못함"),
    "652": ("상품권(케이크 교환권)", "추가대금 환급", ["stdr-item-09-05-r07"], "신유형 상품권 표준약관 제6조(코퍼스 밖)", ""),
    "645": ("신발(가죽)", "청약철회", ["ecom-17-3"], "민법 제581·582조(코퍼스 밖)", ""),
    "644": ("아파트 옵션(장식장)", "계약취소·환급", ["stdr-item-18-01-r06"], "", ""),
    "642": ("자동차보험", "계약해지·보험료 환급", [], "자동차보험 표준약관(코퍼스 밖)", "보험 — 시스템 범위 판별에서 기관 안내로 갈 수 있음"),
    "641": ("초고속인터넷·IPTV", "계약해지 절차", [], "", "조문 인용 없음"),
    "639": ("콘도회원권", "입회금 반환", [], "관광진흥법 제20조 제5항, 같은 법 시행령 제26조(코퍼스 밖)", ""),
    "638": ("보청기", "반품(무료체험)", [], "", "절차 안내형 답변"),
    "635": ("의류(인터넷쇼핑몰)", "환급(배송 지연)", [], "전자상거래법(조 미특정)", ""),
    "634": ("매트리스(리퍼브)", "청약철회·환급", [], "전자상거래법(조 미특정, 내용은 제17조 제3항)", "추정 근거 ecom-17-3"),
    "633": ("안마의자", "환급(반복 하자)", ["stdr-item-04-01-n02"], "", "답변은 '가전제품 등'의 기준 — 안마의자가 그 품목인지 저자 확인"),
}
EXCLUDED = {  # 번호: 사유 (선정 구간 안에서 뺀 것)
    "701": "FAQ kca_0029와 같은 사안(독감으로 공연 관람 못함)",
    "700": "FAQ kca_0502와 같은 사안(SNS 가족사진 당첨 후 원본 고액)",
    "698": "FAQ kca_0519와 같은 사안(성장앨범 만삭촬영 후 해지)",
    "689": "FAQ kca_1038과 같은 사안(인터넷 해지 누락)",
    "686": "FAQ kca_0412와 같은 사안(게임 재화 중복 결제)",
    "675": "FAQ kca_0539와 같은 사안(소파 배송 전 계약금, 보류 세트 문항)",
    "672": "FAQ kca_0982와 같은 사안(정수기 렌탈 해외 이주 위약금)",
    "668": "같은 품목(체육시설) 3건 초과",
    "666": "같은 품목(체육시설) 3건 초과",
    "665": "같은 품목(체육시설) 3건 초과",
    "664": "같은 품목(체육시설) 3건 초과",
    "658": "FAQ kca_0074와 같은 사안(임베딩 0.875)",
    "656": "FAQ kca_0487과 같은 사안(임베딩 0.952)",
    "653": "쟁점이 소송 대응(부당이득반환청구)이라 선정 쟁점에 맞지 않음",
    "647": "FAQ kca_0608·0623과 같은 사안(모바일 교환권 유효기간)",
    "646": "FAQ kca_0525와 같은 사안(미성년자 할부 취소 후 지급명령)",
    "640": "FAQ kca_0422와 같은 사안(미성년자 게임 결제)",
}

LEAK_PROMPT = """아래는 소비자 상담 평가 문항이다. [질문]은 모델에게 주는 입력이고, [정답]은 소비자원의 처리 결과·판단이다(정답에 결과가 있는 것은 당연하다).
점검 대상은 [질문]뿐이다. [질문]의 문장 안에 [정답]의 처리 결과나 판단(환급 가능 여부, 금액 산정 결과, 적용 조문·기준)이 미리 적혀 있는지 보라.
소비자가 바라는 것(요구), 사업자의 주장·거절 사유, 사실관계는 결과가 아니다.
있다면 그 구절을 [질문]에서 글자 그대로 옮겨라. 없으면 빈 문자열.
JSON으로만 답하라: {{"quote": "질문에서 옮긴 구절 또는 빈 문자열", "reason": "한 문장"}}

[질문]
{q}

[정답]
{a}"""


def main() -> int:
    from rag.backends import _openai_client
    from evaluate_v2 import unit_table
    det = {json.loads(l)["no"]: json.loads(l) for l in (V2 / "cases_detail.jsonl").open(encoding="utf-8")}
    sim = json.loads((V2 / "cases_faq_sim.json").read_text(encoding="utf-8"))
    c2 = json.loads((ROOT / "data" / "legal_corpus_v2.json").read_text(encoding="utf-8"))
    T2 = unit_table({**c2, "documents": [d for d in c2["documents"] if not d.get("handmade")]})
    rmap = {}
    with (ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rmap[r["new_id"]] = r["old_ids"]
    client = _openai_client()
    rows, qs = [], []
    for k, no in enumerate(sorted(SEL, key=lambda x: -int(x)), 1):
        item, issue, gold, outside, memo = SEL[no]
        d = det[no]
        missing = [u for u in gold if u not in T2]
        assert not missing, (no, missing)
        ans = d["answer"]
        cut = ans.find("※")
        judg = (ans[:cut] if cut > 0 else ans).strip()
        v1 = [rmap.get(u, u).replace(" ", "|") if u.startswith("stdr-") else u for u in gold]
        r = client.chat.completions.create(model="gpt-4o", temperature=0, response_format={"type": "json_object"},
                                           messages=[{"role": "user", "content": LEAK_PROMPT.format(q=d["question"], a=judg)}])
        got = json.loads(r.choices[0].message.content or "{}")
        qt = str(got.get("quote", "")).strip()
        norm = lambda t: "".join(t.split())
        leak = {"leak": "있음" if qt and norm(qt) in norm(d["question"]) else "없음",
                "reason": (f"[{qt}] " if qt else "") + str(got.get("reason", "")) + (" (인용 구절이 질문에 없어 '없음'으로 셈)" if qt and norm(qt) not in norm(d["question"]) else "")}
        cid = f"kcase_{no}"
        rows.append({"case_id": cid, "순번": k, "게시판 번호": no, "seq": d["seq"], "URL": d["url"], "목록 URL": d["list_url"],
                     "수정일(게시일 없음)": d["modified"], "사이트 분류": d["category"], "출처": d["source"], "제목": d["title"],
                     "품목(AI 분류)": item, "쟁점(AI 분류)": issue,
                     "질문(사실관계·요구)": d["question"], "정답(처리 결과·판단 이유)": judg, "원 답변 전문": ans,
                     "명시 근거(v2 ID, AI 대응)": " ".join(gold), "명시 근거(v1 ID, 대응표 역변환)": " ".join(v1),
                     "코퍼스 밖·조 미특정 인용": outside,
                     "유사 FAQ(임베딩 상위 3)": " ".join(f"{i}:{s}" for i, s in sim[no]),
                     "AI 점검: 결과 누출(gpt-4o)": leak.get("leak", ""), "AI 점검 사유": leak.get("reason", ""), "AI 메모": memo,
                     "저자 판정(y/n)": "", "저자 수정(질문)": "", "저자 수정(정답)": "", "저자 수정(명시 근거)": "", "저자 메모": ""})
        qs.append({"id": cid, "source": "kca_case", "background": "", "question": d["question"], "answer": judg, "contexts": gold,
                   "contexts_v1": v1, "n_hops": len(gold), "dispute_type": issue, "item": item, "url": d["url"], "modified": d["modified"],
                   "verified_by": "AI 초안(저자 검수 전)"})
        print(f"  {cid} {item} | 근거 {len(gold)} | 누출 {leak.get('leak')}", flush=True)
    with (V2 / "cases_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (V2 / "questions_cases.jsonl").open("w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    with (V2 / "cases_excluded.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["게시판 번호", "제목", "제외 사유"])
        for no, why in sorted(EXCLUDED.items(), key=lambda x: -int(x[0])):
            w.writerow([no, det[no]["title"], why])
    print(f"검수 시트 {len(rows)}행, 제외 {len(EXCLUDED)}건, 누출 '있음' {sum(r['AI 점검: 결과 누출(gpt-4o)'] == '있음' for r in rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
