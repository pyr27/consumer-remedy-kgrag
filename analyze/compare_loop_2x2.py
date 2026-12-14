#!/usr/bin/env python3
"""생성 모델 × 검증 루프 2×2 (11-21). 개발 42, 같은 fill61 묶음(11-17 실행) 고정.

    python analyze/compare_loop_2x2.py [--runs s55=v10_s55_loop_dev mini=v10_mini_loop_dev]

각 실행의 '루프 없음' = 같은 실행의 1차 답변(run_<tag>_1st), '루프 있음' = 최종(run_<tag>).
  → 루프 전후 차이는 재생성·조건부 전환이 일어난 문항에서만 난다(같은 텍스트는 채점 캐시로 같은 점수).
발동 정밀도 = 발동(재생성) 문항 중 1차 답이 결론 0 또는 근거 0이었던 수.
발동 재현율 = 1차 해로운 답(확정인데 결론 0 또는 근거 0) 중 발동된 수.
과잉 보류 = 정답 근거가 묶음에 전부 있는데 보류.
채점 r2 gpt-4o AI(저자 검수 전). mini 생성기는 검증기와 같은 gpt-4o-mini(한계).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from compare_loop import both, full_in, harmful, load_judge, load_run  # noqa: E402

PRICE = {"claude": (2.0, 10.0), "gpt-4o-mini": (0.15, 0.60)}  # per 1M 입력·출력 가정


def zero(j: dict) -> bool:
    return int(j["conclusion"]) == 0 or int(j["evidence"]) == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["Sonnet 5.5=v10_s55_loop_dev", "gpt-4o-mini=v10_mini_loop_dev"])
    args = ap.parse_args()
    cols, data = [], {}
    for spec in args.runs:
        name, tag = spec.split("=", 1)
        R = load_run(tag)
        J1, JF = load_judge(f"{tag}_1st"), load_judge(tag)
        ids = sorted(JF)
        loop = {i: R[i]["loop"] for i in ids}
        trig = [i for i in ids if loop[i]["regen_reasons"]]
        data[name] = dict(R=R, J1=J1, JF=JF, ids=ids, loop=loop, trig=trig)
        cols += [f"{name} 루프 없음", f"{name} 루프 있음"]

    def cell(col: str, fn):
        name, kind = col.rsplit(" 루프 ", 1)
        d = data[name]
        return fn(d, d["J1"] if kind == "없음" else d["JF"], kind == "있음")

    rows = [
        ("정확한 답(결론·근거 2)", lambda d, J, f: f"{sum(both(J[i]) for i in d['ids'])}/{len(d['ids'])}"),
        ("해로운 답", lambda d, J, f: sum(harmful(J[i]) for i in d["ids"])),
        ("확정/조건부/보류", lambda d, J, f: "/".join(str(sum(J[i].get("answer_type") == t for i in d["ids"])) for t in ("확정", "조건부", "보류"))),
        ("결론 2", lambda d, J, f: sum(int(J[i]["conclusion"]) == 2 for i in d["ids"])),
        ("근거 0점", lambda d, J, f: sum(int(J[i]["evidence"]) == 0 for i in d["ids"])),
        ("과잉 보류", lambda d, J, f: sum(full_in(d["R"][i]) and J[i].get("answer_type") == "보류" for i in d["ids"])),
        ("재생성 발동", lambda d, J, f: f"{len(d['trig'])}" if f else "-"),
        ("발동 정밀도(1차 결론·근거 0점)", lambda d, J, f: f"{sum(zero(d['J1'][i]) for i in d['trig'])}/{len(d['trig'])}" if f else "-"),
        ("발동 재현율(1차 해로운 답 중 발동)",
         lambda d, J, f: (lambda h: f"{sum(i in d['trig'] for i in h)}/{len(h)}")([i for i in d["ids"] if harmful(d["J1"][i])]) if f else "-"),
        ("생성기 호출/문항", lambda d, J, f: f"{sum(d['loop'][i]['n_sonnet'] for i in d['ids']) / len(d['ids']):.2f}" if f else "1.00"),
        ("생성 비용/문항(추정)", lambda d, J, f: cost(d, f)),
    ]

    def cost(d, final):
        model = d["R"][d["ids"][0]]["loop"]["calls"][0]["model"]
        pin, pout = PRICE["claude"] if model.startswith("claude") else PRICE.get(model, (0, 0))
        tot = 0.0
        for i in d["ids"]:
            calls = [c for c in d["loop"][i]["calls"] if c["kind"] != "verify"]
            calls = calls if final else calls[:1]
            tot += sum(c["tokens_in"] / 1e6 * pin + c["tokens_out"] / 1e6 * pout for c in calls)
        return f"${tot / len(d['ids']):.4f}"

    print("개발 42, fill61 묶음 고정(11-17), r2 gpt-4o AI 채점(저자 검수 전)\n")
    print("| 지표 | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for label, fn in rows:
        print(f"| {label} | " + " | ".join(str(cell(c, fn)) for c in cols) + " |")

    from split_report import generation_split_table
    print("\n근거 1개 / 2개+ 분리 (11-23 보고 규칙)")
    split_cols = {}
    for name, d in data.items():
        split_cols[f"{name} 루프 없음"] = (d["R"], d["J1"])
        split_cols[f"{name} 루프 있음"] = (d["R"], d["JF"])
    print(generation_split_table(split_cols))

    for name, d in data.items():
        reasons = Counter(r for i in d["ids"] for r in d["loop"][i]["regen_reasons"])
        actions = Counter(d["loop"][i]["final_action"] for i in d["ids"])
        first = Counter((d["loop"][i]["llm_checks"][0] or {}).get("support", "검증 안 함") for i in d["ids"])
        types1 = Counter(d["loop"][i]["tails"][0].get("type") or "꼬리X" for i in d["ids"])
        print(f"\n[{name}] 발동 {len(d['trig'])}/{len(d['ids'])}, 사유(중복): " + ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
        print("  1차 꼬리 결론 유형: " + ", ".join(f"{k} {v}" for k, v in types1.most_common()))
        print("  1차 verify_llm: " + ", ".join(f"{k} {v}" for k, v in first.most_common()))
        print("  finalize: " + ", ".join(f"{k} {v}" for k, v in actions.most_common()))
        print("| id | 사유 | 처리 | 1차 결론/근거/유형 | 최종 결론/근거/유형 | 변화 |")
        print("|---|---|---|---|---|---|")
        for i in d["ids"]:
            if d["loop"][i]["final_action"] == "none":
                continue
            j1, jf = d["J1"][i], d["JF"][i]
            ch = []
            if both(j1) != both(jf):
                ch.append("정확 " + ("획득" if both(jf) else "상실"))
            if harmful(j1) != harmful(jf):
                ch.append("해로움 " + ("발생" if harmful(jf) else "해소"))
            print(f"| {i}{'*' if full_in(d['R'][i]) else ''} | {','.join(d['loop'][i]['regen_reasons']) or '-'} | {d['loop'][i]['final_action']} "
                  f"| {j1['conclusion']}/{j1['evidence']}/{j1.get('answer_type')} | {jf['conclusion']}/{jf['evidence']}/{jf.get('answer_type')} | {', '.join(ch) or '-'} |")
        h_missed = [i for i in d["ids"] if harmful(d["J1"][i]) and i not in d["trig"]]
        print(f"  발동 안 된 1차 해로운 답: {', '.join(h_missed) or '없음'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
