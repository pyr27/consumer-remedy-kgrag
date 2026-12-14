#!/usr/bin/env python3
"""분석 논문용 분석 1~3과 그림용 CSV (12-08 저자 지시, 정의는 docs/analysis_conditions.md 2~4절 — 계산 전에 커밋). 모델 호출 없음.

    NEO4J_URI=bolt://localhost:7688 python analyze/paper_analysis.py

- 분석 1(C): 최종 48·새 세트, 명시 근거가 묶음에 모두/일부/없음 그룹별 LLM only 대 RAG, 요점 단위 비교, 환각 지표.
- 분석 2(D): RAG (5)가 유보한 문항·누락한 핵심 요점에서 LLM only 판정 분포와 인용 조문 오류.
- 분석 3(E): 질의–단위 코사인(저장된 질문 벡터), 상관·AUC, τ 모의 계산(개발 42에서만 정함).
출력: results/paper/*.csv, results/paper/paper_analysis.json, results/paper/paper_analysis.md(표).
OpenAI 키를 지운 채 실행한다 — 라우팅 캐시·질문 벡터 파일에 없는 것이 필요하면 실패한다(호출 0 보장).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OPENAI_API_KEY"] = "no-calls"
os.environ.pop("OPENAI_BASE_URL", None)
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kg"), str(ROOT / "analyze")]
OUT = ROOT / "results" / "v2"
PAPER = ROOT / "results" / "paper"
PAPER.mkdir(parents=True, exist_ok=True)
J = os.environ.get("PAPER_JUDGE", "B")  # 12-13: 기본 B(주 판정). C2판은 PAPER_JUDGE=C2 — 판정본만 바뀌고 정의·계산은 같다
SFX = "" if J == "C2" else f"_{J}"

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from gen_noretrieval import cited_articles  # noqa: E402
from gold_ids import alts  # noqa: E402
from grade_v3_code import load_points  # noqa: E402
from score_points_v3 import W, metrics  # noqa: E402

HEDGE = re.compile(r"확인할 수 없|확인되지 않|확인이 어렵|자료에 없|자료만으로는|찾을 수 없|판단하기 어렵|단정하기 어렵|알 수 없")
LAW_PRE = ("ecom-", "enf-", "door-", "doorenf-", "term-", "cons-", "consenf-", "inst-", "instenf-")
MAP_OVERRIDE = {"stdg-b2-246": {"stdr-item-04-11-r27"}}
QFILE = {"dev": "questions_faq.jsonl", "final": "questions_final.jsonl", "cases": "questions_cases.jsonl"}
SETNAME = {"dev": "개발 42", "final": "최종 48", "cases": "새 세트 30"}
VERD = ["일치", "부분", "누락", "모순"]

# ---------- 공통 ----------
NEW_OF, OLD_OF = defaultdict(set), defaultdict(set)
for r in csv.DictReader((ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig")):
    for o in r["old_ids"].split():
        NEW_OF[o].add(r["new_id"])
        OLD_OF[r["new_id"]].add(o)
NEW_OF.update(MAP_OVERRIDE)
CORPUS = json.loads((ROOT / "data" / "legal_corpus_v2.json").read_text(encoding="utf-8"))
DOCS = {d["doc_id"] for d in CORPUS["documents"]}
DOC_OF = {u["unit_id"]: d["doc_id"] for d in CORPUS["documents"] for u in d.get("units", [])}


def hit(tok: str, pool: set) -> bool:
    return any(u in pool or bool(NEW_OF.get(u, set()) & pool) or bool(OLD_OF.get(u, set()) & pool) for u in alts(tok))


def docs_of(u: str) -> set[str]:
    if u in DOC_OF:
        return {DOC_OF[u]}
    return {DOC_OF[n] for n in NEW_OF.get(u, set()) if n in DOC_OF}


def load_qs(s):
    return {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "v2" / QFILE[s]).open(encoding="utf-8") if l.strip()}


def load_run(tag):
    return {r["id"]: r for r in json.loads((OUT / f"run_{tag}.json").read_text(encoding="utf-8"))}


def load_grade(tag):
    return json.loads((OUT / f"grade_v3_{tag}_{J}_v3p3.json").read_text(encoding="utf-8"))["items"]


def has(tag):
    return (OUT / f"grade_v3_{tag}_{J}_v3p3.json").exists()


def drop_missing(L):
    """판정본이 없는 실행이 들어간 비교는 빼고, 뺀 것을 표 앞에 적는다(12-12: B판에서 cas5_v2final_r1 미채점)."""
    gone = []
    for s in list(A1):
        keep = [c for c in A1[s] if all(has(t) for t in c[1] + c[2])]
        gone += [f"분석 1 {SETNAME[s]} {c[0]}" for c in A1[s] if c not in keep]
        A1[s] = keep
    for s in list(A2):
        keep = [x for x in A2[s] if has(x[0]) and has(x[1])]
        gone += [f"분석 2 {SETNAME[s]} `{x[0]}`" for x in A2[s] if x not in keep]
        A2[s] = keep
    for s in list(E_SETS):
        if not all(has(t) for t in E_SETS[s]["rag"] + E_SETS[s]["llm"]):
            gone.append(f"분석 3 {SETNAME[s]}")
            del E_SETS[s]
    if gone:
        L += [f"> **판정본({J})이 없어 뺀 비교**: " + ", ".join(gone) + ".", ""]


def core_points(P, i):
    return [p for p in P[i] if p["상태"] == "채점" and p["중요도"] == "핵심"]


def verdict(G, i, pid):
    return G[i]["final"]["points"][pid]["verdict"]


def qscore(G, P, i):
    cp = core_points(P, i)
    if not cp:
        return None
    v = [verdict(G, i, p["point_id"]) for p in cp]
    return {"score": sum(W.get(x, 0.0) for x in v) / len(v), "match": v.count("일치"), "partial": v.count("부분"), "contra": v.count("모순"), "n": len(v)}


def contra_all(G, P, i):
    return sum(verdict(G, i, p["point_id"]) == "모순" for p in P[i] if p["상태"] == "채점")


def ref_docs(q, P, i):
    toks = list(q["contexts"]) + [t for p in P[i] for t in (p["근거 unit_id"] or "").split()]
    return {d for t in toks for u in alts(t) for d in docs_of(u)}


def llm_cite_errors(answer, q, P, i):
    got, n_other, _ = cited_articles(answer)
    inc = {g for g in got if g in DOCS}
    return {"cited": len(got), "not_in_corpus": len(got - inc), "other_law": n_other, "diff_from_ref": len(inc - ref_docs(q, P, i))}


def rag_cite_errors(G, q, P, i):
    code = G[i]["code"]
    law_docs = {d for u in code["cited"] if u.startswith(LAW_PRE) for d in docs_of(u)}
    return {"cited": len(code["cited"]), "outside_pack": len(code["outside_pack"]), "invalid": len(code["invalid"]), "diff_from_ref": len(law_docs - ref_docs(q, P, i)), "law_articles": len(law_docs)}


def mean(x):
    x = [v for v in x if v is not None]
    return statistics.mean(x) if x else float("nan")


def f3(x):
    return "—" if x != x else f"{x:.3f}"


# ---------- 분석 1 ----------
A1 = {"final": [("(4)", ["fin4_fill61_r1", "fin4_fill61_r2"], ["fin1_noret_r1", "fin1_noret_r2"]),
                ("(5)", ["fin5_v2final_r1", "fin5_v2final_r2"], ["fin1_noret_r1", "fin1_noret_r2"])],
      "cases": [("(5)", ["cas5_v2final_r1"], ["cas1_noret_r1"])]}
GROUPS = ["모두 있음", "일부", "없음", "명시 근거 없음"]


def analysis1(L, data, rows_csv):
    L += ["## 분석 1 — 근거를 찾았을 때 (C)", "",
          f"> 회차는 짝지어 비교했다. 값은 '1회차 · 2회차'이고, 새 세트는 1회분이다. 점수 = 핵심 점수(문항 평균). AI 채점({J}).", ""]
    data["a1"] = {}
    for s, conds in A1.items():
        qs = load_qs(s)
        P, Q = load_points(s)
        for cname, rtags, ltags in conds:
            L += [f"### {SETNAME[s]} — RAG {cname} 대 LLM only", "",
                  "| 그룹(명시 근거가 묶음에) | 문항 | LLM only 점수 | RAG 점수 | LLM only 핵심 일치 | RAG 핵심 일치 | LLM only 핵심 모순 | RAG 핵심 모순 | 핵심 요점 |",
                  "|---|---|---|---|---|---|---|---|---|"]
            per_round = []
            for rt, lt in zip(rtags, ltags):
                R, GR, GL, RL = load_run(rt), load_grade(rt), load_grade(lt), load_run(lt)
                grp = {}
                for i in Q:
                    pack = set(R[i]["provided_units"])
                    gold = qs[i]["contexts"]
                    if not gold:
                        grp[i] = "명시 근거 없음"
                    else:
                        h = [hit(t, pack) for t in gold]
                        grp[i] = "모두 있음" if all(h) else ("없음" if not any(h) else "일부")
                # 요점 단위
                pt = defaultdict(lambda: {"llm": Counter(), "rag": Counter()})
                for i in Q:
                    pack = set(R[i]["provided_units"])
                    for p in core_points(P, i):
                        toks = (p["근거 unit_id"] or "").split()
                        if not toks:
                            continue
                        k = "근거가 묶음에 있음" if all(hit(t, pack) for t in toks) else "근거가 묶음에 없음"
                        pt[k]["llm"][verdict(GL, i, p["point_id"])] += 1
                        pt[k]["rag"][verdict(GR, i, p["point_id"])] += 1
                # 환각
                hall = {"llm": Counter(), "rag": Counter()}
                for i in Q:
                    for k, v in llm_cite_errors(RL[i]["model_answer"], qs[i], P, i).items():
                        hall["llm"][k] += v
                    for k, v in rag_cite_errors(GR, qs[i], P, i).items():
                        hall["rag"][k] += v
                    hall["llm"]["contra_core"] += qscore(GL, P, i)["contra"] if qscore(GL, P, i) else 0
                    hall["rag"]["contra_core"] += qscore(GR, P, i)["contra"] if qscore(GR, P, i) else 0
                    hall["llm"]["contra_all"] += contra_all(GL, P, i)
                    hall["rag"]["contra_all"] += contra_all(GR, P, i)
                per_round.append({"grp": grp, "GR": GR, "GL": GL, "pt": pt, "hall": hall, "rt": rt, "lt": lt})
            res = {}
            for g in GROUPS:
                cells = []
                for pr in per_round:
                    ids = [i for i in Q if pr["grp"][i] == g]
                    sl = [qscore(pr["GL"], P, i) for i in ids]
                    sr = [qscore(pr["GR"], P, i) for i in ids]
                    c = {"n": len(ids), "llm": mean([x["score"] for x in sl if x]), "rag": mean([x["score"] for x in sr if x]),
                         "llm_m": sum(x["match"] for x in sl if x), "rag_m": sum(x["match"] for x in sr if x),
                         "llm_c": sum(x["contra"] for x in sl if x), "rag_c": sum(x["contra"] for x in sr if x), "core": sum(x["n"] for x in sl if x)}
                    cells.append(c)
                    rows_csv["groups"].append({"set": s, "rag_cond": cname, "rag_tag": pr["rt"], "llm_tag": pr["lt"], "group": g, **c})
                res[g] = cells
                if all(c["n"] == 0 for c in cells):
                    continue
                j = lambda k, fmt=str: " · ".join(fmt(c[k]) for c in cells)
                L.append(f"| {g} | {j('n')} | {j('llm', f3)} | {j('rag', f3)} | {j('llm_m')} | {j('rag_m')} | {j('llm_c')} | {j('rag_c')} | {j('core')} |")
            L += ["", "요점 단위(근거 unit_id가 있는 핵심 요점, 판정 분포 일치/부분/누락/모순):", "",
                  "| 요점 그룹 | 요점 수 | LLM only | RAG |", "|---|---|---|---|"]
            for k in ("근거가 묶음에 있음", "근거가 묶음에 없음"):
                cells = [pr["pt"][k] for pr in per_round]
                n = " · ".join(str(sum(c["llm"].values())) for c in cells)
                dl = " · ".join("/".join(str(c["llm"][v]) for v in VERD) for c in cells)
                dr = " · ".join("/".join(str(c["rag"][v]) for v in VERD) for c in cells)
                L.append(f"| {k} | {n} | {dl} | {dr} |")
                for pr in per_round:
                    rows_csv["points"].append({"set": s, "rag_cond": cname, "rag_tag": pr["rt"], "group": k, **{f"llm_{v}": pr["pt"][k]["llm"][v] for v in VERD}, **{f"rag_{v}": pr["pt"][k]["rag"][v] for v in VERD}})
            hl = [pr["hall"] for pr in per_round]
            j2 = lambda side, k: " · ".join(str(h[side][k]) for h in hl)
            L += ["", "환각 지표(문항 합계):", "",
                  "| 지표 | LLM only | RAG |", "|---|---|---|",
                  f"| (a) 핵심 모순 | {j2('llm', 'contra_core')} | {j2('rag', 'contra_core')} |",
                  f"| (a) 모순(부수 포함) | {j2('llm', 'contra_all')} | {j2('rag', 'contra_all')} |",
                  f"| 인용한 조·ID 수 | {j2('llm', 'cited')}(인식한 법의 조) | {j2('rag', 'cited')}(단위 ID) |",
                  f"| (b) ① 말뭉치에 없는 조(인식한 법) | {j2('llm', 'not_in_corpus')} | {j2('rag', 'invalid')}(없는 ID) |",
                  f"| (b) ② 인식하지 못한 법의 조문 언급(민법·고시 등) | {j2('llm', 'other_law')} | 해당 없음 |",
                  f"| (b) ③ 말뭉치에 있으나 그 문항 근거와 다른 조(법률·시행령) | {j2('llm', 'diff_from_ref')} | {j2('rag', 'diff_from_ref')} (인용 조 {j2('rag', 'law_articles')}) |",
                  f"| (b) RAG 묶음 밖 ID 인용 | 해당 없음 | {j2('rag', 'outside_pack')} |", ""]
            data["a1"][f"{s}:{cname}"] = {"groups": res, "points": [{k: {"llm": dict(pr["pt"][k]["llm"]), "rag": dict(pr["pt"][k]["rag"])} for k in pr["pt"]} for pr in per_round],
                                          "hall": [{k: dict(v) for k, v in h.items()} for h in hl]}


# ---------- 분석 2 ----------
A2 = {"final": [("fin5_v2final_r1", "fin1_noret_r1"), ("fin5_v2final_r2", "fin1_noret_r2")],
      "cases": [("cas5_v2final_r1", "cas1_noret_r1")],
      "dev": [("v20_cand_m5o_r1_dev", "v18_noretrieval_dev"), ("v20_cand_m5o_r2_dev", "v18_noretrieval_dev")]}


def hedge_sentences(t):
    return [s for s in re.split(r"(?<=[.?!])\s+|\n+", t or "") if HEDGE.search(s)]


def analysis2(L, data):
    L += ["## 분석 2 — RAG가 유보했을 때 (D, 사후 분석)", "",
          f"> 유보 문구 정규식: `{HEDGE.pattern}`. 값은 회차별로 '·'로 나눴다. 개발 42는 참고(LLM only는 v18 1회를 두 회차에 같이 씀).", "",
          "| 세트 | 대상 | 수 | LLM only 판정(일치/부분/누락/모순) | LLM only 핵심 점수 | RAG 핵심 점수 | LLM only 인용 오류 ①/②/③ |", "|---|---|---|---|---|---|---|"]
    data["a2"] = {}
    for s, pairs in A2.items():
        if not pairs:
            continue
        qs = load_qs(s)
        P, Q = load_points(s)
        acc = {"q": [], "p": []}
        for rt, lt in pairs:
            R, RL, GR, GL = load_run(rt), load_run(lt), load_grade(rt), load_grade(lt)
            hq = [i for i in Q if hedge_sentences(R[i]["model_answer"])]
            dist_q = Counter(verdict(GL, i, p["point_id"]) for i in hq for p in core_points(P, i))
            ce = Counter()
            for i in hq:
                ce.update(llm_cite_errors(RL[i]["model_answer"], qs[i], P, i))
            miss = [(i, p) for i in Q for p in core_points(P, i) if verdict(GR, i, p["point_id"]) == "누락"]
            dist_p = Counter(verdict(GL, i, p["point_id"]) for i, p in miss)
            ce_p = Counter()
            for i in sorted({i for i, _ in miss}):
                ce_p.update(llm_cite_errors(RL[i]["model_answer"], qs[i], P, i))
            acc["q"].append({"n": len(hq), "n_sent": sum(len(hedge_sentences(R[i]["model_answer"])) for i in hq), "dist": dist_q, "ce": ce,
                             "llm": mean([qscore(GL, P, i)["score"] for i in hq if qscore(GL, P, i)]), "rag": mean([qscore(GR, P, i)["score"] for i in hq if qscore(GR, P, i)]), "ids": hq})
            acc["p"].append({"n": len(miss), "nq": len({i for i, _ in miss}), "dist": dist_p, "ce": ce_p})
        j = lambda lst, f: " · ".join(f(x) for x in lst)
        dist = lambda x: "/".join(str(x["dist"][v]) for v in VERD)
        cef = lambda x: f"{x['ce']['not_in_corpus']}/{x['ce']['other_law']}/{x['ce']['diff_from_ref']}"
        L.append(f"| {SETNAME[s]} | ① 유보 문장이 있는 문항 (핵심 요점 판정) | {j(acc['q'], lambda x: str(x['n']) + '문항')} (유보 문장 {j(acc['q'], lambda x: str(x['n_sent']))}) | {j(acc['q'], dist)} | {j(acc['q'], lambda x: f3(x['llm']))} | {j(acc['q'], lambda x: f3(x['rag']))} | {j(acc['q'], cef)} |")
        L.append(f"| {SETNAME[s]} | ② RAG가 누락한 핵심 요점 | {j(acc['p'], lambda x: str(x['n']) + '요점(' + str(x['nq']) + '문항)')} | {j(acc['p'], dist)} | — | — | {j(acc['p'], cef)} |")
        data["a2"][s] = {k: [{kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in x.items()} for x in v] for k, v in acc.items()}
    L += ["", "- 인용 오류 ①/②/③ = 말뭉치에 없는 조 / 인식하지 못한 법의 조문 언급 / 말뭉치에 있으나 그 문항 근거와 다른 조(해당 문항들의 LLM only 답변 합계).", ""]


# ---------- 분석 3 ----------
E_SETS = {"dev": {"rag": ["v20_cand_m5o_r1_dev", "v20_cand_m5o_r2_dev"], "llm": ["v18_noretrieval_dev"]},
          "final": {"rag": ["fin5_v2final_r1", "fin5_v2final_r2"], "llm": ["fin1_noret_r1", "fin1_noret_r2"]},
          "cases": {"rag": ["cas5_v2final_r1"], "llm": ["cas1_noret_r1"]}}


def auc(score, label):
    pos = [s for s, l in zip(score, label) if l]
    neg = [s for s, l in zip(score, label) if not l]
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def similarity(d):
    import quote as QT
    import retrieve as R
    cache = {}
    for line in QT.QVEC_CACHE.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            cache[r["k"]] = r["v"]
    ids, UV = QT.unit_vectors(d)
    pos = {u: k for k, u in enumerate(ids)}
    out = {}
    for s in E_SETS:
        qs = load_qs(s)
        R0 = load_run(E_SETS[s]["rag"][0])
        for i in R0:
            q = qs[i]
            text = f"{q.get('background', '')}\n{q['question']}".strip()
            info = R.analyze(d, text)
            kw = info.get("keywords")
            qtext = f"{text}\n쟁점: {info.get('issue', '')}\n용어: {', '.join(kw)}" if kw else text
            v = np.array(cache[hashlib.sha1((R.EMBED_MODEL + "\n" + qtext).encode()).hexdigest()], dtype=np.float32)
            v /= np.linalg.norm(v)
            sims = UV @ v
            pk = sorted((sims[pos[u]] for u in R0[i]["provided_units"] if u in pos), reverse=True)
            al = np.sort(sims)[::-1]
            out[(s, i)] = {"pack_max": float(pk[0]), "pack_top5": float(np.mean(pk[:5])), "corpus_max": float(al[0]), "corpus_top5": float(np.mean(al[:5]))}
    return out


def analysis3(L, data, rows_csv, sim):
    L += ["## 분석 3 — 유사도 점수 (E, 사후 모의 계산)", "",
          f"> 새 세트 결과를 본 뒤 설계한 **사후 모의 계산**이며, 실제 시스템으로 생성·채점하지 않았다. 질의 벡터는 저장된 것(12-07 고정), 단위 벡터는 v2 그래프의 것. AI 채점({J}).", "",
          "### 상관·AUC (스피어만 ρ, 괄호는 p값)", "",
          "| 세트 | 신호 | 문항 | (i) 명시 근거 재현 | (ii) 전부 포함 AUC | (iii) RAG 핵심 점수 | (iv) RAG − LLM only |", "|---|---|---|---|---|---|---|"]
    data["a3"] = {"corr": {}, "tau": {}}
    per = {}
    for s, cfg in E_SETS.items():
        qs = load_qs(s)
        P, Q = load_points(s)
        R0 = load_run(cfg["rag"][0])
        GRs = [load_grade(t) for t in cfg["rag"]]
        GLs = [load_grade(t) for t in cfg["llm"]]
        rows = []
        for i in Q:
            gold = qs[i]["contexts"]
            pack = set(R0[i]["provided_units"])
            rec = (sum(hit(t, pack) for t in gold) / len(gold)) if gold else None
            full = all(hit(t, pack) for t in gold) if gold else None
            rs = mean([qscore(G, P, i)["score"] if qscore(G, P, i) else None for G in GRs])
            ls = mean([qscore(G, P, i)["score"] if qscore(G, P, i) else None for G in GLs])
            row = {"set": s, "qid": i, **sim[(s, i)], "recall": rec, "full": full, "rag_core": rs, "llm_core": ls, "diff": rs - ls if rs == rs and ls == ls else None}
            rows.append(row)
            rows_csv["scatter"].append(row)
        per[s] = rows
        for sig in ("pack_max", "pack_top5", "corpus_max", "corpus_top5"):
            def sp(key, rows=rows, sig=sig):
                xs = [(r[sig], r[key]) for r in rows if r[key] is not None and r[key] == r[key]]
                if len(xs) < 3:
                    return "—", None
                rho, p = spearmanr([a for a, _ in xs], [b for _, b in xs])
                return f"{rho:.2f} ({p:.2f}, n={len(xs)})", float(rho)
            ri, rii, riii, riv = sp("recall"), None, sp("rag_core"), sp("diff")
            g = [r for r in rows if r["full"] is not None]
            a = auc([r[sig] for r in g], [r["full"] for r in g])
            data["a3"]["corr"][f"{s}:{sig}"] = {"recall": ri[1], "auc": a, "rag_core": riii[1], "diff": riv[1]}
            L.append(f"| {SETNAME[s]} | {sig} | {len(rows)} | {ri[0]} | {f3(a) if a == a else '—'} (양성 {sum(r['full'] for r in g)}/{len(g)}) | {riii[0]} | {riv[0]} |")

    # τ 모의 계산 — 신호 = pack_top5(미리 고정), 개발 42에서 정함
    sig = "pack_top5"
    P, Q = load_points("dev")
    dev_sig = {r["qid"]: r[sig] for r in per["dev"]}
    vals = sorted(set(dev_sig.values()))
    cands = [float("-inf")] + vals + [(a + b) / 2 for a, b in zip(vals, vals[1:])]
    cands = sorted(set(cands))
    GRd, GLd = load_grade("v20_cand_m5o_r1_dev"), load_grade("v18_noretrieval_dev")

    def sim_switch(GR, GL, P, Q, sg, tau):
        sw = {i for i in Q if sg[i] < tau}
        G = {i: (GL[i] if i in sw else GR[i]) for i in Q}
        m = metrics(G, P, Q)
        return sw, m

    def sim_refuse(GR, P, Q, sg, tau):
        ans = [i for i in Q if sg[i] >= tau]
        sc_all, m, cn, cm = [], Counter(), 0, 0
        for i in Q:
            x = qscore(GR, P, i)
            if x is None:
                continue
            sc_all.append(x["score"] if i in ans else 0.0)
        for i in ans:
            x = qscore(GR, P, i)
            if x:
                m["match"] += x["match"]
                m["contra"] += x["contra"]
                m["n"] += x["n"]
        sa = mean([qscore(GR, P, i)["score"] for i in ans if qscore(GR, P, i)])
        content = sum(bool(GR[i]["summary"]["correct_content_no_type"]) for i in ans)
        return {"answered": len(ans), "n": len(Q), "score_answered": sa, "score_all_refused0": mean(sc_all), "contra": m["contra"], "match": m["match"], "core_n": m["n"],
                "acc_points": m["match"] / m["n"] if m["n"] else float("nan"), "content_rate": content / len(ans) if ans else float("nan")}

    best1 = best2 = None
    for k, tau in enumerate(cands):
        sw, m = sim_switch(GRd, GLd, P, Q, dev_sig, tau)
        key1 = (-m["점수 core"], m["핵심 모순"], len(sw), k)
        if best1 is None or key1 < best1[0]:
            best1 = (key1, tau)
        r = sim_refuse(GRd, P, Q, dev_sig, tau)
        if r["answered"] / r["n"] >= 0.7:
            key2 = (r["contra"], -r["answered"], k)
            if best2 is None or key2 < best2[0]:
                best2 = (key2, tau)
    tau1, tau2 = best1[1], best2[1]
    data["a3"]["tau"] = {"signal": sig, "tau_switch": tau1, "tau_refuse": tau2, "n_candidates": len(cands)}
    L += ["", f"### τ 모의 계산 (신호 = 묶음 상위 5 평균, τ는 개발 42에서만 정함; 후보 {len(cands)}개)", "",
          f"- ① LLM only 전환 τ = {tau1:.4f}" if tau1 != float("-inf") else "- ① LLM only 전환 τ = 전환 없음(−∞)",
          f"- ② 답변하지 않음 τ = {tau2:.4f}" if tau2 != float("-inf") else "- ② 답변하지 않음 τ = 거부 없음(−∞)", "",
          "| 세트·회차 | 방식 | 전환·거부 | 핵심 점수 | 핵심 모순 | 답한 문항 핵심 일치율 | 답한 문항 유형 뺀 내용 맞음 |", "|---|---|---|---|---|---|---|"]
    runs = [("dev", "개발 42 (τ를 고른 세트)", "v20_cand_m5o_r1_dev", "v18_noretrieval_dev"),
            ("final", "최종 48 1회차", "fin5_v2final_r1", "fin1_noret_r1"), ("final", "최종 48 2회차", "fin5_v2final_r2", "fin1_noret_r2"),
            ("cases", "새 세트 30", "cas5_v2final_r1", "cas1_noret_r1")]
    for s, nm, rt, lt in [x for x in runs if x[0] in E_SETS and has(x[2]) and has(x[3])]:
        P, Q = load_points(s)
        sg = {r["qid"]: r[sig] for r in per[s]}
        GR, GL = load_grade(rt), load_grade(lt)
        base = metrics(GR, P, Q)
        base_r = sim_refuse(GR, P, Q, sg, float("-inf"))
        sw, m = sim_switch(GR, GL, P, Q, sg, tau1)
        content_sw = sum(bool((GL if i in sw else GR)[i]["summary"]["correct_content_no_type"]) for i in Q)
        r = sim_refuse(GR, P, Q, sg, tau2)
        L.append(f"| {nm} | RAG (5)만 | 0/{len(Q)} | {base['점수 core']:.3f} | {base['핵심 모순']} | {base_r['acc_points']:.1%} | {base_r['content_rate']:.1%} |")
        L.append(f"| {nm} | ① LLM only 전환 | {len(sw)}/{len(Q)} ({len(sw) / len(Q):.0%}) | {m['점수 core']:.3f} | {m['핵심 모순']} | {m['핵심 일치'] / m['핵심 요점']:.1%}(전체) | {content_sw / len(Q):.1%}(전체) |")
        L.append(f"| {nm} | ② 답변하지 않음 | {len(Q) - r['answered']}/{len(Q)} ({1 - r['answered'] / len(Q):.0%}) | {f3(r['score_answered'])}(답한 문항) · {f3(r['score_all_refused0'])}(거부 0점) | {r['contra']} | {r['acc_points']:.1%} | {r['content_rate']:.1%} |")
        data["a3"]["tau"][nm] = {"switch": sorted(sw), "switch_metrics": m, "refuse": r, "base": base}
        rows_csv["tau"].append({"run": nm, "rag": rt, "llm": lt, "switch_n": len(sw), "switch_core_score": m["점수 core"], "switch_core_contra": m["핵심 모순"],
                                "refuse_n": len(Q) - r["answered"], "refuse_score_answered": r["score_answered"], "refuse_score_all0": r["score_all_refused0"], "refuse_core_contra": r["contra"],
                                "base_core_score": base["점수 core"], "base_core_contra": base["핵심 모순"], "n": len(Q)})
    L.append("")


# ---------- 세트 × 조건 점수 (F 그림용) ----------
SCORE_RUNS = {"dev": [("LLM only (1)", "v18_noretrieval_dev"), ("v2-final (5)", "v20_cand_m5o_r1_dev"), ("v2-final (5)", "v20_cand_m5o_r2_dev"),
                      ("RAG w/ Oracle O1", "v21_o1_r1_dev"), ("RAG w/ Oracle O1", "v21_o1_r2_dev"), ("RAG w/ Oracle O2", "v21_o2_r1_dev"), ("RAG w/ Oracle O2", "v21_o2_r2_dev")],
              "final": [("LLM only (1)", "fin1_noret_r1"), ("LLM only (1)", "fin1_noret_r2"), ("RAG w/o Graph (3)", "fin3_b1_61_r1"), ("RAG w/o Graph (3)", "fin3_b1_61_r2"),
                        ("RAG w/ Graph (4)", "fin4_fill61_r1"), ("RAG w/ Graph (4)", "fin4_fill61_r2"), ("v2-final (5)", "fin5_v2final_r1"), ("v2-final (5)", "fin5_v2final_r2"),
                        ("(부록) (2) 범위 없는 flat 61", "fin2_noroute61_r1"), ("(부록) (2) 범위 없는 flat 61", "fin2_noroute61_r2"), ("(부록) (6) v1", "fin6_v1_r1"), ("(부록) (6) v1", "fin6_v1_r2"),
                        ("RAG w/ Oracle O1", "fin_o1_r1"), ("RAG w/ Oracle O2", "fin_o2_r1")],
              "cases": [("LLM only (1)", "cas1_noret_r1"), ("v2-final (5)", "cas5_v2final_r1"), ("(부록) (6) v1", "cas6_v1_r1")]}


def scores(L, rows_csv):
    L += [f"## 세트 × 조건 점수 ({J}, AI 채점)", "", "| 세트 | 조건 | 실행 | 핵심 점수 | 전체 점수 | 핵심 요점 일치 | 핵심 모순 | 모순(부수 포함) | 유형 뺀 내용 | 유형 뺀 내용+근거 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s, lst in SCORE_RUNS.items():
        P, Q = load_points(s)
        for cname, tag in lst:
            if not (OUT / f"grade_v3_{tag}_{J}_v3p3.json").exists():
                L.append(f"| {SETNAME[s]} | {cname} | `{tag}` | 미생성·미채점 | | | | | | |")
                continue
            m = metrics(load_grade(tag), P, Q)
            if m is None:
                L.append(f"| {SETNAME[s]} | {cname} | `{tag}` | 판정본 불완전 | | | | | | |")
                continue
            nc = cname.startswith("LLM only")
            L.append(f"| {SETNAME[s]} | {cname} | `{tag}` | {m['점수 core']:.3f} | {m['점수 all']:.3f} | {m['핵심 일치']}/{m['핵심 요점']} | {m['핵심 모순']} | {m['모순(부수 포함)']} | {m['내용']}/{len(Q)} | {'해당 없음' if nc else str(m['내용+근거']) + '/' + str(len(Q))} |")
            rows_csv["scores"].append({"set": s, "condition": cname, "tag": tag, "core_score": m["점수 core"], "all_score": m["점수 all"], "core_match": m["핵심 일치"], "core_points": m["핵심 요점"],
                                       "core_contra": m["핵심 모순"], "contra_all": m["모순(부수 포함)"], "content": m["내용"], "content_cite": None if nc else m["내용+근거"], "n": len(Q)})
    L += ["", "- '유형 뺀 내용+근거'는 채점기의 엄격 대조값이다. 최종 48 v2 조건의 대응 기준 주 값은 `paper_tables_final.py` 표를 따른다.", ""]


def write_csv(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (PAPER / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    from build_graph import connect
    L = ["# 분석 논문 수치 — 자동 생성 표 (analyze/paper_analysis.py)", "", f"> AI 채점({J}). 정의는 docs/analysis_conditions.md. 모델 호출 없음.", ""]
    data = {}
    rows_csv = defaultdict(list)
    drop_missing(L)
    scores(L, rows_csv)
    analysis1(L, data, rows_csv)
    analysis2(L, data)
    d = connect()
    try:
        sim = similarity(d)
    finally:
        d.close()
    analysis3(L, data, rows_csv, sim)
    write_csv(f"scores_set_condition{SFX}.csv", rows_csv["scores"])
    write_csv(f"evidence_groups{SFX}.csv", rows_csv["groups"])
    write_csv(f"evidence_points{SFX}.csv", rows_csv["points"])
    write_csv(f"similarity_scatter{SFX}.csv", rows_csv["scatter"])
    write_csv(f"tau_sim{SFX}.csv", rows_csv["tau"])
    (PAPER / f"paper_analysis{SFX}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else str(o)), encoding="utf-8")
    (PAPER / f"paper_analysis{SFX}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
