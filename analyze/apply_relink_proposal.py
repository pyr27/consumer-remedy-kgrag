#!/usr/bin/env python3
"""별표 행 재연결 제안을 필요 근거에 '저자 승인 전'으로 임시 반영하고, 개발 42 검색 묶음으로 다시 센다 (12-02 저자 지시). LLM·검색 호출 없음.

    python analyze/apply_relink_proposal.py [--packs s0,s2,m2]

입력: data/v2/needed_gold_stdg_pending_dev_제안.csv (저자가 넣어 둔 제안 — '제안자' 열에 적힌 대로 저자 확인 전)
  제안의 '복원 후 새 unit_id'는 11-30 파서의 ID다. 12-02 파서 수정으로 일부 ID가 밀렸으므로 **본문으로 다시 매칭**한다:
  11-30 대응표(git 03aff9b의 data/stdg_restore_map.csv)에서 그 ID의 본문(분쟁유형·해결기준·비고, 공백 무시)을 찾고 → 지금 대응표에서 같은 본문의 단위.
  같은 본문이 없으면 글자 2-gram 겹침이 가장 큰 단위를 고르고 '본문 불일치'로 표시한다.
출력: data/v2/needed_gold_dev_provisional.csv — 문항별 필요 근거(승인분, 그대로) + 임시 반영분(저자 승인 전). needed_gold_dev.csv는 바꾸지 않는다.
  한 칸에 ID가 둘이고 메모가 '둘 중 하나면'이면 OR 묶음('a|b'), 아니면 각각 필요.
셈: 임시 반영분은 묶음 단위로 센다(OR 묶음은 하나라도 들면 1). v1 그래프(복원 전)에는 stdr ID가 없으므로 그 행의 '옛 unit_id(표 조각)'가 묶음에 있으면 든 것으로 본다.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data" / "v2"
RK = ROOT / "results" / "kg"


def norm(t: str) -> str:
    return re.sub(r"\s+", "", t or "")


def body(r: dict) -> str:
    return norm(r["분쟁유형"] + "→" + r["해결기준"] + r["비고·글"])


def grams(t: str) -> set[str]:
    return {t[i:i + 2] for i in range(len(t) - 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", default="s0,s2,m2")
    a = ap.parse_args()
    old_csv = subprocess.run(["git", "show", "03aff9b:data/stdg_restore_map.csv"], cwd=ROOT, capture_output=True).stdout.decode("utf-8-sig")
    old = {r["new_id"]: r for r in csv.DictReader(io.StringIO(old_csv))}
    with (ROOT / "data" / "stdg_restore_map.csv").open(encoding="utf-8-sig") as f:
        new = list(csv.DictReader(f))
    by_body = {}
    for r in new:
        by_body.setdefault((r["item_id"], body(r)), r["new_id"])
    with (V2 / "needed_gold_stdg_pending_dev_제안.csv").open(encoding="utf-8-sig") as f:
        prop = list(csv.DictReader(f))
    with (V2 / "needed_gold_dev.csv").open(encoding="utf-8-sig") as f:
        base = list(csv.DictReader(f))
    add: dict[str, list[dict]] = {}
    log = []
    for r in prop:
        ids = r["복원 후 새 unit_id"].split()
        if not ids:
            continue
        mapped = []
        for i in ids:
            o = old[i]
            n = by_body.get((o["item_id"], body(o)))
            how = "같은 본문" if n else "본문 불일치(겹침 최대)"
            if not n:
                cand = [x for x in new if x["item_id"] == o["item_id"]]
                n = max(cand, key=lambda x: len(grams(body(x)) & grams(body(o))) / max(1, len(grams(body(o)))))["new_id"]
            mapped.append(n)
            log.append((r["qid"], r["옛 unit_id(표 조각)"], i, n, how, "ID 바뀜" if i != n else ""))
        either = "둘 중 하나" in r["메모"]
        groups = ["|".join(mapped)] if either else mapped
        for g in groups:
            add.setdefault(r["qid"], []).append({"group": g, "old": r["옛 unit_id(표 조각)"], "status": r["상태"], "memo": r["메모"]})
    # 같은 문항에서 같은 묶음이 두 번 나오면 한 번만
    for q in add:
        seen, uniq = set(), []
        for x in add[q]:
            if x["group"] not in seen:
                seen.add(x["group"])
                uniq.append(x)
        add[q] = uniq
    rows = []
    for b in base:
        ex = add.get(b["qid"], [])
        rows.append({"qid": b["qid"], "명시 근거": b["명시 근거"], "필요 근거(승인분)": b["필요 근거"],
                     "임시 반영(저자 승인 전) — 별표 복원 단위": " ".join(x["group"] for x in ex),
                     "임시 반영의 옛 조각": " ".join(x["old"] for x in ex), "임시 반영의 원래 상태": " / ".join(dict.fromkeys(x["status"][:12] for x in ex)),
                     "표시": "저자 승인 전(12-02 제안 임시 반영)" if ex else ""})
    with (V2 / "needed_gold_dev_provisional.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_groups = sum(len(v) for v in add.values())
    print(f"제안 {len(prop)}행 중 새 ID가 적힌 행 {sum(bool(r['복원 후 새 unit_id'].split()) for r in prop)} → 임시 반영 묶음 {n_groups}개, 문항 {len(add)} ({sorted(add)})")
    print(f"  ID 다시 매칭: 같은 본문 {sum(l[4] == '같은 본문' for l in log)} / 본문 불일치 {sum(l[4] != '같은 본문' for l in log)}, ID가 바뀐 것 {[(l[0], l[2], '→', l[3]) for l in log if l[5]]}")
    n_base = sum(len(b["필요 근거"].split()) for b in base)
    explicit = {b["qid"]: len(b["명시 근거"].split()) for b in base}
    print(f"\n필요 근거: 승인분 {n_base} + 임시 반영 {n_groups} = {n_base + n_groups} (임시 반영분은 저자 승인 전)")
    print("| 묶음 | 조건 | 승인분 재현(/{}) | 임시 반영분 재현(/{}) | 합(/{}) | 전부 포함: 승인분만 | 전부 포함: 임시 반영 포함 | 임시 반영 포함, 근거 1개 / 2개+ |".format(n_base, n_groups, n_base + n_groups))
    print("|---|---|---|---|---|---|---|---|")
    label = {"s0": "v1", "s1": "v2 복원(11-30 파서)", "s2": "v2 복원(파서 수정)", "m2": "v2 복원 + 병행 검색"}
    for tag in a.packs.split(","):
        d = json.loads((RK / f"packs_v2eval_{tag}.json").read_text(encoding="utf-8"))
        v1 = d["graph"] == "v1"
        for cond in ("fill61", "b1_61"):
            hb = hp = fb = fp = 0
            one = many = n1 = n2 = 0
            miss = []
            for b in base:
                pack = set(d["packs"][b["qid"]][cond])
                need = b["필요 근거"].split()
                h = sum(u in pack for u in need)
                ex = add.get(b["qid"], [])
                e = sum((x["old"] in pack) if v1 else any(u in pack for u in x["group"].split("|")) for x in ex)
                miss += [(b["qid"], x["group"]) for x in ex if not ((x["old"] in pack) if v1 else any(u in pack for u in x["group"].split("|")))]
                hb += h
                hp += e
                fb += h == len(need)
                ok = h == len(need) and e == len(ex)
                fp += ok
                if explicit[b["qid"]] == 1:
                    n1 += 1
                    one += ok
                else:
                    n2 += 1
                    many += ok
            print(f"| {label.get(tag, tag)} | {cond} | {hb} | {hp} | {hb + hp} | {fb}/42 | {fp}/42 | {one}/{n1} · {many}/{n2} |")
            if cond == "fill61":
                print(f"|  |  └ 못 든 임시 반영분 {len(miss)}: {', '.join(q + ' ' + g for q, g in miss)} | | | | | |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
