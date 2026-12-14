#!/usr/bin/env python3
"""새 세트(피해구제사례 30) 결과 원인 분석용 자료 (12-07 저자 지시). 모델 호출 없음 — 실행 파일·묶음·판정본·말뭉치만 읽는다.

    python analyze/cases_failure.py     # → results/v2/cases_failure_data.json, 표는 표준 출력(docs/cases_failure_analysis.md에 옮김)

1 실행 점검: (5) v2-final 답변의 범위 밖 안내·유보 문구(정규식), 업종 판별(1·2단계)과 업종 자리 단위의 품목.
2 문항별 핵심 요점 점수 (1)·(5)·(6), (1)보다 (5)가 낮은 문항을 차이 큰 순.
3 비교 대상 요점: (5)의 핵심 모순 + (1) 일치·(5) 누락/모순인 핵심 요점 → 요점 / (5) 판정 근거 문장과 그 문단의 인용 ID·본문 / (1) 판정 근거 문장 /
  그 문항의 명시 근거·요점 근거가 (5) 묶음에 있었는지. 원인 분류는 이 자료를 보고 Claude Code가 붙인다(AI 초안, docs에 적음).
4 세트별(개발 42 · 최종 48 · 새 세트 30) 명시 근거 재현(v2-final 묶음, v1 묶음)과 업종 판별이 맞은 비율.
  재현은 대응 기준: 별표 Ⅱ 조각(stdg-b2)은 그 조각을 담은 복원 단위(stdr)가 묶음에 있으면 인정하고, 반대로 v1 묶음에서는 stdr 정답을 대응하는 stdg-b2 조각으로 인정한다.
  기준 품목 = 명시 근거 단위의 품목(stdr ID의 품목, stdg-b2는 대응표의 item_id, std-<품종>은 item_categories.csv의 std_docs). 맞음 = v2-final의 판별 품목(items ∪ items_parallel)에 기준 품목이 하나라도 있음.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analyze"))
from gold_ids import alts  # noqa: E402
from grade_v3_code import load_points  # noqa: E402

OUT = ROOT / "results" / "v2"
RK = ROOT / "results" / "kg"
W = {"일치": 1.0, "부분": 0.5, "누락": 0.0, "모순": -1.0}
ID_RE = re.compile(r"\[([a-z]+[0-9a-z_\-|]*?(?:-[0-9a-z_]+)+)\]")
UNSURE = re.compile(r"확인할 수 없|확인되지 않|확인이 어렵|자료에 없|자료만으로는|판단하기 어렵|단정하기 어렵|알 수 없")
SCOPE = re.compile(r"범위(를| 밖| 바깥)|다루지 않|상담 범위|안내만|담당 기관에 문의")


def restore():
    item_of, new_of, old_of = {}, defaultdict(set), defaultdict(set)
    for r in csv.DictReader((ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig")):
        item_of[r["new_id"]] = r["item_id"]
        for o in r["old_ids"].split():
            new_of[o].add(r["new_id"])
            old_of[r["new_id"]].add(o)
            item_of.setdefault(o, r["item_id"])
    return item_of, new_of, old_of


def item_table():
    names, std = {}, {}
    for r in csv.DictReader((ROOT / "data" / "item_categories.csv").open(encoding="utf-8-sig")):
        names[r["item_id"]] = r["name"]
        for s in filter(None, r["std_docs"].split("|")):
            std[s] = r["item_id"]
    return names, std


def unit_item(u: str, item_of, std) -> str | None:
    if u in item_of:
        return item_of[u]
    m = re.match(r"stdr-(item-\d+-\d+)-", u)
    if m:
        return m.group(1)
    m = re.match(r"(std-\d+)-", u)
    return std.get(m.group(1)) if m else None


def corpus_text():
    c = json.loads((ROOT / "data" / "legal_corpus_v2.json").read_text(encoding="utf-8"))
    return {u["unit_id"]: (d.get("title", "") + " " + u.get("label", "") + " " + u.get("text", "")).strip() for d in c["documents"] for u in d.get("units", [])}


def mapped_hit(tok: str, pool: set, new_of, old_of) -> bool:
    return any(u in pool or bool(new_of.get(u, set()) & pool) or bool(old_of.get(u, set()) & pool) for u in alts(tok))


def paragraph(answer: str, ev: str) -> str:
    """판정 근거 문장이 든 문단(빈 줄로 나눔). 못 찾으면 앞 20자로 다시 찾고, 그래도 없으면 빈 문자열."""
    paras = [p for p in re.split(r"\n\s*\n", answer) if p.strip()]
    for key in (ev.strip(), ev.strip()[:20]):
        if not key:
            continue
        for p in paras:
            if key in p:
                return p.strip()
    return ""


def main() -> int:
    item_of, new_of, old_of = restore()
    names, std = item_table()
    text = corpus_text()
    P, Q = load_points("cases")
    qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "v2" / "questions_cases.jsonl").open(encoding="utf-8") if l.strip()}
    sub = {r["qid"]: r["하위 집합"] for r in csv.DictReader((ROOT / "data" / "v2" / "cases_subsets.csv").open(encoding="utf-8-sig"))}
    runs = {t: {r["id"]: r for r in json.loads((OUT / f"run_{t}.json").read_text(encoding="utf-8"))} for t in ("cas1_noret_r1", "cas5_v2final_r1", "cas6_v1_r1")}
    G = {t: json.loads((OUT / f"grade_v3_{t}_C2_v3p3.json").read_text(encoding="utf-8"))["items"] for t in runs}
    packs = json.loads((RK / "packs_v2eval_cm5o.json").read_text(encoding="utf-8"))
    packs = packs.get("packs", packs)
    data: dict = {"check": [], "scores": [], "points": [], "sets": []}

    # 1 실행 점검
    print("## 1. 실행 점검 — (5) v2-final")
    print("| 문항 | 하위 집합 | 라우팅 | 업종 1단계 묶음 | 업종 판별(품목) | 업종 자리 수 | 업종 자리 품목 | 유보 문구 수 | 범위 밖 문구 | 기준 품목(명시 근거) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for i in sorted(Q, reverse=True):
        p, a = packs[i], runs["cas5_v2final_r1"][i]["model_answer"]
        its = list(dict.fromkeys((p.get("items") or []) + (p.get("items_parallel") or [])))
        slot_items = sorted({unit_item(u, item_of, std) or "?" for u in p.get("item_slot") or []})
        gold_items = sorted({x for t in qs[i]["contexts"] for u in alts(t) if (x := unit_item(u, item_of, std))})
        uns = sorted(set(m.group(0) for m in UNSURE.finditer(a)))
        n_uns, lead = len(UNSURE.findall(a)), bool(UNSURE.search(a[:200]))
        sc = sorted(set(m.group(0) for m in SCOPE.finditer(a)))
        row = {"qid": i, "sub": sub[i], "route": p["route"], "groups": p.get("item_groups"), "items": its, "slot_n": len(p.get("item_slot") or []),
               "slot_items": slot_items, "unsure": uns, "n_unsure": n_uns, "unsure_in_first200": lead, "scope": sc, "gold_items": gold_items}
        data["check"].append(row)
        fmt = lambda L: ", ".join(f"{x} {names.get(x, '')[:14]}" for x in L) or "-"
        print(f"| {i} | {sub[i][-1]} | {','.join(p['route'])} | {','.join(p.get('item_groups') or []) or '-'} | {fmt(its)} | {row['slot_n']} | {fmt(slot_items)} | "
              f"{n_uns}{' (첫 200자)' if lead else ''} | {' · '.join(sc) or '-'} | {fmt(gold_items)} |")

    # 2 문항별 점수
    def qscore(t, i):
        cp = [p for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심"]
        return sum(W.get(G[t][i]["final"]["points"][p["point_id"]]["verdict"], 0.0) for p in cp) / len(cp) if cp else None
    rows = []
    for i in Q:
        s = [qscore(t, i) for t in runs]
        if s[0] is None:
            continue
        rows.append((i, *s))
    rows.sort(key=lambda r: (r[2] - r[1]))
    print("\n## 2. 문항별 핵심 요점 점수 ((5) − (1) 오름차순)")
    print("| 문항 | 하위 집합 | 핵심 요점 수 | (1) 검색 없음 | (5) v2-final | (6) v1 | (5) − (1) |")
    print("|---|---|---|---|---|---|---|")
    for i, a, b, c in rows:
        n = sum(p["중요도"] == "핵심" for p in P[i])
        data["scores"].append({"qid": i, "n_core": n, "s1": a, "s5": b, "s6": c})
        print(f"| {i} | {sub[i][-1]} | {n} | {a:.2f} | {b:.2f} | {c:.2f} | {b - a:+.2f} |")
    print(f"(5) < (1): {sum(b < a for _, a, b, _ in rows)}문항, 같음 {sum(b == a for _, a, b, _ in rows)}, (5) > (1) {sum(b > a for _, a, b, _ in rows)} / 핵심 요점이 있는 {len(rows)}문항")

    # 3 비교 대상 요점
    print("\n## 3. 비교 대상 요점")
    for i in sorted(Q, reverse=True):
        pack = set(runs["cas5_v2final_r1"][i]["provided_units"])
        for p in P[i]:
            if p["중요도"] != "핵심":
                continue
            v1 = G["cas1_noret_r1"][i]["final"]["points"][p["point_id"]]
            v5 = G["cas5_v2final_r1"][i]["final"]["points"][p["point_id"]]
            v6 = G["cas6_v1_r1"][i]["final"]["points"][p["point_id"]]
            if not (v5["verdict"] == "모순" or (v1["verdict"] == "일치" and v5["verdict"] in ("누락", "모순"))):
                continue
            a5 = runs["cas5_v2final_r1"][i]["model_answer"]
            para = paragraph(a5, v5.get("evidence", "")) if v5.get("evidence") else ""
            cited = list(dict.fromkeys(u for m in ID_RE.findall(para) for u in m.split("|")))
            pgold = p["근거 unit_id"].split()
            rec = {"qid": i, "sub": sub[i], "pid": p["point_id"], "type": p["유형"], "point": p["요점 문장"], "v1": v1["verdict"], "v5": v5["verdict"], "v6": v6["verdict"],
                   "ev5": v5.get("evidence", ""), "why5": v5.get("reason", ""), "para5": para, "cited5": cited,
                   "cited5_text": {u: text.get(u, "(말뭉치에 없음)")[:220] for u in cited},
                   "ev1": v1.get("evidence", ""), "why1": v1.get("reason", ""),
                   "gold_q": qs[i]["contexts"], "gold_q_in_pack": [mapped_hit(t, pack, new_of, old_of) for t in qs[i]["contexts"]],
                   "gold_p": pgold, "gold_p_in_pack": [mapped_hit(t, pack, new_of, old_of) for t in pgold],
                   "slot_items": next(r["slot_items"] for r in data["check"] if r["qid"] == i), "items": next(r["items"] for r in data["check"] if r["qid"] == i)}
            data["points"].append(rec)
            print(f"- {p['point_id']} ({sub[i][-1]}, {p['유형']}) (1){v1['verdict']} (5){v5['verdict']} (6){v6['verdict']} | 명시 근거 묶음 {rec['gold_q_in_pack'] or '-'} 요점 근거 {rec['gold_p_in_pack'] or '-'} | 인용 {cited}")

    # 4 세트별
    print("\n## 4. 세트별 명시 근거 재현과 업종 판별")
    sets = [("개발 42", "questions_faq.jsonl", "packs_v2eval_m5o", "v9_s55_graph_fill61_dev"),
            ("최종 48", "questions_final.jsonl", "packs_v2eval_fm5o", "fin6_v1_r1"),
            ("새 세트 30", "questions_cases.jsonl", "packs_v2eval_cm5o", "cas6_v1_r1")]
    print("| 세트 | 명시 근거(칸) | 재현 v2-final 묶음 | 재현 v1 묶음 | 전부 포함 v2-final(근거 있는 문항) | 기준 품목이 있는 문항 | 업종 판별 맞음 | 판별 품목 없음 | 다른 품목 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, qf, pk, v1run in sets:
        qq = [json.loads(l) for l in (ROOT / "data" / "v2" / qf).open(encoding="utf-8") if l.strip()]
        if name == "개발 42":
            qq = [q for q in qq if q["id"] in json.loads((RK / f"{pk}.json").read_text(encoding="utf-8"))["packs"]]
        pp = json.loads((RK / f"{pk}.json").read_text(encoding="utf-8"))
        pp = pp.get("packs", pp)
        v1p = {r["id"]: set(r["provided_units"]) for r in json.loads((OUT / f"run_{v1run}.json").read_text(encoding="utf-8"))}
        tot = h2 = h1 = full = withg = 0
        ig = ok = none = wrong = 0
        for q in qq:
            g = q.get("contexts_v1") if name == "새 세트 30" else None
            gold = q["contexts"]
            s2 = set(pp[q["id"]]["fill61"]) | set(pp[q["id"]].get("item_slot") or [])  # v2-final 묶음 = fill61 + 업종 자리
            tot += len(gold)
            hits = [mapped_hit(t, s2, new_of, old_of) for t in gold]
            h2 += sum(hits)
            h1 += sum(mapped_hit(t, v1p.get(q["id"], set()), new_of, old_of) for t in (g or gold))
            if gold:
                withg += 1
                full += all(hits)
            gi = {x for t in gold for u in alts(t) if (x := unit_item(u, item_of, std))}
            if gi:
                ig += 1
                sel = set(pp[q["id"]].get("items") or []) | set(pp[q["id"]].get("items_parallel") or [])
                if sel & gi:
                    ok += 1
                elif not sel:
                    none += 1
                else:
                    wrong += 1
        data["sets"].append({"set": name, "gold": tot, "rec_v2": h2, "rec_v1": h1, "full_v2": full, "with_gold": withg, "item_q": ig, "item_ok": ok, "item_none": none, "item_wrong": wrong})
        print(f"| {name} | {tot} | {h2}/{tot} ({h2 / tot:.0%}) | {h1}/{tot} ({h1 / tot:.0%}) | {full}/{withg} | {ig} | {ok}/{ig} | {none} | {wrong} |")
    # 1-b 유보 문구 세트 비교(같은 정규식)
    print("\n## 1-b. 유보 문구 — 세트·조건별")
    print("| 세트 | 조건 | 답변 수 | 유보 문구가 있는 답변 | 답변당 평균 | 첫 200자에 유보 문구 |")
    print("|---|---|---|---|---|---|")
    data["hedge"] = []
    for sname, cname, tag in [("개발 42", "v2-final 후보", "v20_cand_m5o_r1_dev"), ("최종 48", "(1) 검색 없음", "fin1_noret_r1"), ("최종 48", "(5) v2-final", "fin5_v2final_r1"),
                              ("최종 48", "(6) v1", "fin6_v1_r1"), ("새 세트 30", "(1) 검색 없음", "cas1_noret_r1"), ("새 세트 30", "(5) v2-final", "cas5_v2final_r1"), ("새 세트 30", "(6) v1", "cas6_v1_r1")]:
        A = [r["model_answer"] or "" for r in json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))]
        n = [len(UNSURE.findall(a)) for a in A]
        lead = sum(bool(UNSURE.search(a[:200])) for a in A)
        data["hedge"].append({"set": sname, "cond": cname, "run": tag, "n": len(A), "with": sum(x > 0 for x in n), "mean": sum(n) / len(A), "lead200": lead})
        print(f"| {sname} | {cname} (`{tag}`) | {len(A)} | {sum(x > 0 for x in n)} | {sum(n) / len(A):.1f} | {lead} |")
    (OUT / "cases_failure_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
