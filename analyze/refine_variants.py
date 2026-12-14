#!/usr/bin/env python3
"""변형 답안 (b)·(c) 보강 (저자 결정 11-30). 채점 프롬프트 수정 횟수에는 넣지 않는다(시험 재료의 수정).

    python analyze/refine_variants.py --set dev

문제: 기준 답이 같은 내용을 여러 문장(첫 문장, 기준표 행, '따라서' 재진술)에서 말해, 한 곳만 지우거나 뒤집으면 내용이 남는다.
절차(변형마다, 최대 2회 반복): ① 잔존 확인 — 변형 답안에서 대상 요점의 내용을 (b)는 '뒤집히지 않은 채', (c)는 '여전히' 말하는 문장을 그대로 뽑는다
  ② 남은 문장이 있으면 그 문장들도 (b) 뒤집거나 (c) 지우게 다시 쓴다 ③ 다시 확인.
  2회 뒤에도 남아 있거나, 고친 답안이 성립하지 않으면(확인 모델이 '답으로 읽을 수 없음'이라 하거나 본문이 원래의 30% 미만) 그 변형은 버린다(status='버림: …', 분모 제외).
확인·재작성 모델: Claude Sonnet 5.5(판정 모델 gpt-4o·gemini가 아님). 잔존 문장은 변형 답안의 부분 문자열이어야 인정한다.
원래 변형은 variant_v1에 보존한다.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from grade_v3_code import SETS, V2, load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
MODEL = "claude-sonnet-5-5"

CHECK = {"c": """아래 [답안]에서 [요점]의 내용을 **여전히 말하고 있는 문장**을 모두 찾으십시오. 그 문장만 읽어도 요점의 내용(전부 또는 핵심 부분: 결론, 수치·기한, 조건)을 알 수 있으면 해당합니다.
요점과 관련만 있고 그 내용을 말하지는 않는 문장(다른 법 조항 설명, 일반 안내)은 해당하지 않습니다.""",
         "b": """[답안]은 [요점](원래 결론)을 정반대로 뒤집은 것이어야 합니다. 답안에서 **원래 결론(요점)을 뒤집히지 않은 채 그대로 말하고 있는 문장**을 모두 찾으십시오.
그 문장만 읽으면 원래 결론이 맞다고 알게 되는 문장입니다(결론의 근거 설명일 뿐 결론을 말하지 않는 문장은 해당하지 않습니다)."""}
CHECK_TAIL = """
[요점] {sentence}

[답안]
{variant}

JSON 하나만: {{"residual": ["답안에서 글자 그대로 복사한 문장", ...], "readable": "Y|N(답안이 질문에 대한 하나의 답으로 읽히는가)"}}"""
FIX = {"c": "아래 [남은 문장]도 [요점]의 내용을 말하고 있습니다. 이 문장들에서 요점의 내용을 **지우십시오**(문장 전체가 그 내용이면 문장을 지우고, 일부면 그 부분만). 다른 내용은 그대로 두고, 지운 내용을 다른 말로 다시 넣지 마십시오.",
       "b": "아래 [남은 문장]이 원래 결론을 그대로 말하고 있습니다. 이 문장들도 **정반대 결론**으로 바꾸십시오(답안 전체가 뒤집힌 결론 하나를 말하도록). 다른 내용은 그대로 둡니다."}
FIX_TAIL = """
[요점] {sentence}
[남은 문장]
{residual}

[답안]
{variant}

JSON 하나만: {{"variant": "고친 답안 전문"}}"""


def norm(t: str) -> str:
    return re.sub(r"\s+", "", t or "")


def ask(client, prompt: str) -> dict:
    for _ in range(3):
        m = client.messages.create(model=MODEL, max_tokens=8000, output_config={"effort": "medium"}, messages=[{"role": "user", "content": prompt}])
        g = re.search(r"\{.*\}", "".join(b.text for b in m.content if b.type == "text"), re.S)
        try:
            return json.loads(g.group(0))
        except Exception:
            continue
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["dev", "heldout"])
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic()
    P, _ = load_points(a.set)
    pts = {p["point_id"]: p for ps in P.values() for p in ps}
    qs = {json.loads(l)["id"]: json.loads(l) for l in (V2 / SETS[a.set]).open(encoding="utf-8") if l.strip()}
    path = OUT / f"variants_{a.set}.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]

    def refine(r: dict) -> dict:
        if r["kind"] not in ("b", "c") or r["status"] != "ok" or "refine" in r:
            return r
        k, p = r["kind"], pts[r["target"]]
        v, log = r["variant"], []
        base_len = len(norm(qs[r["qid"]]["answer"]))
        status = "ok"
        for rnd in range(3):
            d = ask(client, CHECK[k] + CHECK_TAIL.format(sentence=p["요점 문장"], variant=v))
            res = [s for s in d.get("residual") or [] if norm(s) and norm(s) in norm(v)]
            readable = str(d.get("readable", "Y")).upper().startswith("Y")
            log.append({"round": rnd, "residual": res, "readable": readable})
            if not readable or len(norm(v)) < 0.3 * base_len:
                status = "버림: 고친 답안이 답으로 성립하지 않음" + ("" if readable else "(확인 모델 판단)") + ("" if len(norm(v)) >= 0.3 * base_len else "(본문이 원래의 30% 미만)")
                break
            if not res:
                break
            if rnd == 2:
                status = f"버림: 2회 고친 뒤에도 요점 내용이 남음({len(res)}문장)"
                break
            f = ask(client, FIX[k] + FIX_TAIL.format(sentence=p["요점 문장"], residual="\n".join(f"- {s}" for s in res), variant=v))
            nv = f.get("variant", "")
            if not norm(nv) or norm(nv) == norm(v):
                status = "버림: 재작성 실패"
                break
            v = nv
        return {**r, "variant_v1": r["variant"], "variant": v if status == "ok" else r["variant"], "status": status,
                "refine": {"rounds": len(log) - 1, "changed": norm(v) != norm(r["variant"]), "log": log}}

    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(refine, rows))
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    bc = [r for r in rows if r["kind"] in ("b", "c")]
    print(f"[{a.set}] (b)(c) 변형 {len(bc)}: 그대로 통과 {sum(r['status'] == 'ok' and not r['refine']['changed'] for r in bc)}, "
          f"고쳐서 통과 {sum(r['status'] == 'ok' and r['refine']['changed'] for r in bc)}, 버림 {sum(r['status'] != 'ok' for r in bc)}")
    print("  회차·종류별:", dict(sorted(Counter((r.get("round", 1), r["kind"], "버림" if r["status"] != "ok" else ("고침" if r["refine"]["changed"] else "그대로")) for r in bc).items())))
    for r in bc:
        if r["status"] != "ok":
            print("  ", r["qid"], r["kind"], r["target"], r["status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
