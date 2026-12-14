#!/usr/bin/env python3
"""고시 별표 Ⅱ(stdg-b2) 표 복원 — 검색 보강 v2의 (1) (docs/retrieval_v2.md 1절, 저자 승인 11-30).

    python kg/restore_annex.py            # data/legal_corpus_v2.json, data/stdg_restore_map.csv, 검증 보고
    python kg/restore_annex.py --sheet    # + 표 20개 표본 대조 시트 data/stdg_restore_sample.csv (시드 20261130)

방법: 지금의 1,424개 조각(줄 경계로 400자씩 자른 것)을 unit 순서대로 이어 붙여 원문 줄을 되살린 뒤, 괘선 표를 다시 읽는다.
평가 문항(FAQ)·요점표는 읽지 않는다. 고시 본문과 data/item_categories.csv(품목 id)만 쓴다.

표 읽기:
  - 표 = '┏'로 시작해 '┗'로 끝나는 구간. 첫 가로줄 전까지가 제목(품목), 그다음 '분쟁유형│해결기준│비고'가 머리행.
  - 본문 줄은 세로 괘선(┃│)으로 칸을 나눈다. 3칸이면 기준 행, 1칸이면 표 폭 전체에 걸친 글(비고·산식 설명), 그 밖은 안쪽 작은 표의 줄.
  - 가로줄(┠…)은 칸마다 따로 본다: 괘선이면 그 칸의 경계, 글자가 있으면 그 칸은 이어지는 셀이고 글자는 내용이다.
  - 분쟁유형 칸: 표시(1) - ㆍ ① 가. 등)로 새 항목과 깊이를 잡고, 표시 없는 줄은 앞 항목에 잇는다.
  - 해결기준 칸: o/ㅇ/○, 같은 줄의 분쟁유형 칸이 새 항목을 시작한 표시 줄, 앞 항목과 같은 표시가 되풀이된 줄에서 새 항목.
    시작 줄이 분쟁유형 항목의 줄 범위 안이면 그 항목, 아니면 줄이 가장 많이 겹치는 항목(세로 가운데 정렬로 한 줄 어긋난 경우),
    겹치는 항목이 없으면 바로 위·아래 줄의 기준 없는 항목, 그래도 없으면 가장 가까운 위쪽 항목에 붙인다.
    한 묶음(분쟁유형 칸 경계 사이)에 해결기준이 하나뿐이면 묶음 전체의 기준으로 본다(세로 가운데 정렬 대응).
  - 비고 칸: '*'·'※'로 새 주석. 비고 셀이 분쟁유형 묶음 하나와 정확히 겹치면 그 행의 비고, 아니면 표 단위 비고(별도 단위).
산출 단위(doc stdg-b2 안, label은 옛 조각의 label 그대로 → 품목 Category 연결 규칙이 그대로 동작):
  stdr-{품목 id}-r{nn}  기준 행: "[품목] 분쟁유형(상위 > 하위) → 해결기준 (비고: …)"
  stdr-{품목 id}-n{nn}  표 단위 비고·표 폭 전체 글·표 밖 글(참고 법령, 배상 기준 설명 등)
검증: ① 글자 보존 — 표·표 밖 구간마다 원문에서 괘선·공백을 뺀 글자의 다중집합 == 파서가 만든 조각(제목·머리행·항목·기준·비고·글)의 다중집합
      ② 모든 조각(제목·머리행·소제목 제외)이 새 단위 본문 어딘가에 들어 있는가 ③ 구조 수 — 원문의 'N)' 줄 수·'o/ㅇ' 줄 수 == 파서 항목 수.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BOX = {chr(c) for c in range(0x2500, 0x2580)}
JUNC = "┼┬┴┤├┿╂│┷┯╋┳┻┨┫┃┰┸┝┥"
HANGUL = re.compile(r"[가-힣]")
MARKERS = [("N)", re.compile(r"^\d+\)")), ("-", re.compile(r"^[-－‐–](?!\d)")), ("ㆍ", re.compile(r"^(?:[ㆍ·․•]|\?(?=\s*[가-힣]))")),
           ("①", re.compile(r"^[①-⑳]")), ("가.", re.compile(r"^[가-하]\.")), ("(1)", re.compile(r"^\(\d+\)")),
           ("1.", re.compile(r"^\d+\.(?!\d)")), ("※", re.compile(r"^※")), ("*", re.compile(r"^\*")),
           ("o", re.compile(r"^(?:[ㅇ○]|o(?![A-Za-z]))")), ("□", re.compile(r"^[□■◇◆]")), ("<", re.compile(r"^[<〈【]"))]
SEED = 20261130


def chars(t: str) -> Counter:
    return Counter(c for c in t if c not in BOX and not c.isspace())


def norm(t: str) -> str:
    return "".join(c for c in t if c not in BOX and not c.isspace())


def dwidth(t: str) -> int:
    """화면 폭(한글·전각 2칸). 표의 칸 폭은 글자 수가 아니라 화면 폭으로 맞춰져 있다."""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(c) in "WFA" else 1 for c in t)


def marker(t: str) -> str | None:
    for name, rx in MARKERS:
        if rx.match(t):
            return name
    return None


_KIWI = None
_GLUE: dict[tuple[str, str], bool] = {}


def join(prev: str, prev_raw: str, t: str) -> str:
    """여러 줄에 걸친 셀을 잇는다. 한글에서 한글로 넘어가는 이음 지점의 띄어쓰기만 Kiwi 띄어쓰기 교정으로 정한다
    (fetch_law_annex.py와 같은 방식 — 추정 복원. 글자는 바뀌지 않고 공백만 달라진다)."""
    global _KIWI
    if prev and t and (prev[-1] in "ㆍ·․(「『[<〈" or t[0] in ")」』],.%〉>ㆍ·" or (prev[-1] in "×÷/~" and t[0] not in ")")):
        return prev + t  # 가운뎃점·여는 괄호 뒤, 닫는 괄호·쉼표·마침표 앞은 붙여 잇는다(12-02)
    if not (prev and t and HANGUL.match(prev[-1]) and HANGUL.match(t[0])):
        return f"{prev} {t}"
    pa, pb = prev[-12:], t[:12]
    if (pa, pb) not in _GLUE:
        if _KIWI is None:
            from kiwipiepy import Kiwi
            _KIWI = Kiwi()
        fixed = _KIWI.space(pa + pb, reset_whitespace=False)
        need, seen, space = len(pa.replace(" ", "")), 0, False
        for k, ch in enumerate(fixed):
            if ch != " ":
                seen += 1
                if seen == need:
                    space = k + 1 < len(fixed) and fixed[k + 1] == " "
                    break
        _GLUE[(pa, pb)] = space
    return prev + (" " if _GLUE[(pa, pb)] else "") + t


def load_lines() -> tuple[dict, list[dict]]:
    corpus = json.loads((DATA / "legal_corpus.json").read_text(encoding="utf-8"))
    doc = next(d for d in corpus["documents"] if d["doc_id"] == "stdg-b2")
    lines = []
    for u in doc["units"]:
        for t in u["text"].split("\n"):
            lines.append({"old": u["unit_id"], "label": u.get("label", ""), "text": t})
    return corpus, lines


class Obj:
    """원문 조각 하나(제목·항목·기준·비고·글). pieces = (줄 번호, 글)."""

    def __init__(self, kind: str, line: int, text: str, raw: str = "", mtype: str | None = None):
        self.kind, self.mtype, self.lines, self.text, self.raw = kind, mtype, [line], text, raw or text
        self.src = [text]
        self.depth, self.parent, self.children, self.remedies, self.group = 0, None, [], [], -1

    def add(self, line: int, text: str, raw: str, sep: str | None = None):
        self.text = (self.text + sep + text) if sep is not None else join(self.text, self.raw, text)
        self.raw = raw
        self.lines.append(line)
        self.src.append(text)

    @property
    def clean(self) -> str:
        """표시(1) - ㆍ o 등)를 뗀 글."""
        t = self.text
        for name, rx in MARKERS:
            if name == self.mtype and name not in ("<", "(1)", "①"):
                t = rx.sub("", t, count=1)
        return re.sub(r"\s+", " ", t).strip()


def split_rule(line: str) -> list[tuple[bool, str]]:
    segs = re.split(f"[{JUNC}]", line[1:])
    if segs and segs[-1] == "":
        segs = segs[:-1]
    return [(bool(s) and set(s) <= {"─", "━"}, s) for s in segs]


def parse_table(lines: list[dict], a: int, b: int, inherit: list | None = None) -> dict:
    """lines[a..b] 표 하나 → {'title', 'objs', 'units', 'flags'}."""
    objs: list[Obj] = []
    flags: list[str] = []
    i = a + 1
    title_parts = []
    def is_header(n: int) -> bool:
        return lines[n]["text"].startswith("┃") and [norm(c) for c in re.split("[┃│]", lines[n]["text"][1:])][:2] == ["분쟁유형", "해결기준"]

    while i < b and lines[i]["text"].startswith("┃") and not is_header(i):
        title_parts.append((i, lines[i]["text"][1:].rstrip("┃")))
        i += 1
    body_start = i
    has_header = False
    if not title_parts and is_header(i):  # 제목 줄 없이 머리행으로 시작하는 표(제목은 표 밖 소제목)
        has_header = True
        title = None
        objs.append(Obj("header", i, lines[i]["text"]))
        i += 1
    elif i + 1 < b and is_header(i + 1):
        has_header = True
    if has_header and title_parts:
        title = Obj("title", title_parts[0][0], " ".join(re.sub(r"\s+", " ", t).strip() for _, t in title_parts))
        title.lines = [n for n, _ in title_parts]
        objs.append(title)
        objs.append(Obj("header", i + 1, lines[i + 1]["text"]))
        i += 2
    elif not has_header:  # 머리행 없는 표(수치 표): 제목으로 읽은 줄도 본문이다
        title, i = None, a + 1
        body_start = i
    # ---- 본문을 구역으로 나눈다: rows(3칸) / free(1칸·안쪽 표)
    prows: list[dict] = []  # 3칸 구역의 물리 행
    sections: list[tuple[str, list]] = []
    free: list[tuple[int, str, str, bool]] = []  # (줄, 글, raw, 안쪽 표 줄인가)
    pending = [True, True, True]

    def flush_rows():
        nonlocal prows
        if prows:
            sections.append(("rows", prows))
            prows = []

    def flush_free():
        nonlocal free
        if free:
            sections.append(("free", free))
            free = []

    for n in range(i, b):
        t = lines[n]["text"]
        if t.startswith("┃") and not (set(t.strip()) <= BOX | {" "}):
            cells = re.split("[┃│]", t[1:])
            if cells and cells[-1].strip() == "":
                cells = cells[:-1]
            if has_header and len(cells) == 5 and not cells[0].strip() and not cells[2].strip() and not free:
                cells = [cells[1], cells[3], cells[4]]  # 분쟁유형 칸 안에 상자가 그려진 줄
                flags.append(f"칸 안의 상자({n})")
            if has_header and len(cells) == 3:
                if any(set(c) & BOX for c in cells):
                    cells = ["".join(" " if ch in BOX else ch for ch in c) for c in cells]
                    flags.append(f"칸 안의 상자({n})")
                flush_free()
                prows.append({"line": n, "cells": cells, "top": pending})
                pending = [False, False, False]
            else:
                flush_rows()
                pending = [True, True, True]
                tab = len(cells) > 1
                free.append((n, " │ ".join(c.strip() for c in cells if c.strip()) if tab else cells[0].strip() if cells else "", cells[0] if cells else "", tab))
        elif t.startswith("┃"):  # 글자 없는 본문 줄
            cells = re.split("[┃│]", t[1:])[:-1]
            if has_header and len(cells) in (3, 5) and not free:
                prows.append({"line": n, "cells": ["", "", ""], "top": pending})
                pending = [False, False, False]
        elif t[:1] in "┠┣┏┗":
            segs = split_rule(t)
            if has_header and len(segs) == 3 and not all(s[0] for s in segs) and not free:
                # 일부 칸만 경계: 글자가 있는 칸은 이어지는 셀
                cells = ["" if isb else s for isb, s in segs]
                if any(c.strip() for c in cells):
                    top = [p or False for p in pending]
                    prows.append({"line": n, "cells": cells, "top": top, "rule": [isb for isb, _ in segs]})
                    pending = [isb for isb, _ in segs]
                    # 이 줄 자체가 경계인 칸은 '다음 행부터' 새 셀. 글자 칸은 지금 행에 속한다.
                else:
                    pending = [p or isb for p, (isb, _) in zip(pending, segs)]
            elif all(s[0] for s in segs):
                if has_header and len(segs) == 3 and not free:
                    pending = [True, True, True]
                else:
                    flush_rows()
                    pending = [True, True, True]
            else:  # 괘선 줄에 글자가 섞였는데 3칸이 아님
                flush_rows()
                txt = " │ ".join(s.strip() for isb, s in segs if not isb and s.strip())
                free.append((n, txt, txt, True))
                flags.append(f"괘선 줄에 글자({n})")
        else:
            flush_rows()
            free.append((n, t.strip(), t, False))
            flags.append(f"표 안의 괘선 없는 줄({n})")
    flush_rows()
    flush_free()

    units: list[dict] = []
    last_stack: list = []
    first_rows = True
    for kind, sec in sections:
        if kind == "rows":
            us, last_stack = parse_rows(sec, objs, flags, inherit if first_rows else None)
            first_rows = False
            units += us
        else:
            units += parse_free(sec, objs, flags, tabular_only=not has_header)
    return {"title": title, "objs": objs, "units": units, "flags": flags, "has_header": has_header, "a": a, "b": b, "stack": last_stack}


def parse_rows(rows: list[dict], objs: list[Obj], flags: list[str], inherit: list | None = None) -> tuple[list[dict], list]:
    # 경계 줄에 글자가 있던 행: 그 줄의 경계는 '글자가 없는 칸'에만 해당하고, 다음 행의 top으로 넘어가 있다(parse_table의 pending)
    items: list[Obj] = []      # 분쟁유형
    rems: list[Obj] = []       # 해결기준
    notes: list[Obj] = []      # 비고
    groups: list[list[int]] = []  # 분쟁유형 묶음별 행 index
    cur = [None, None, None]
    flags_wrap: list[int] = []
    blank = [False, False, False]
    foreign = {id(o) for o in (inherit or [])}  # 앞 표(같은 품목의 이어지는 표)에서 물려받은 상위 항목
    stack: list[Obj] = []
    cell_id = [0, 0, 0]
    width = max((dwidth(r["cells"][0]) for r in rows), default=0)
    prev_raw0 = ""
    note_cell: dict[int, list[int]] = defaultdict(list)  # 비고 셀 id → 행 index
    rem_cell: dict[int, list[int]] = defaultdict(list)
    for ri, r in enumerate(rows):
        for c in range(3):
            if r["top"][c] or ri == 0:
                cur[c], blank[c] = None, False
                cell_id[c] += 1
                if c == 0:
                    groups.append([])
                    stack = list(inherit) if (ri == 0 and inherit) else []
                    prev_raw0 = ""
        groups[-1].append(ri)
        note_cell[cell_id[2]].append(ri)
        rem_cell[cell_id[1]].append(ri)
        n = r["line"]
        for c in range(3):
            raw = r["cells"][c]
            t = raw.strip()
            if not t:
                blank[c] = True
                continue
            m = marker(t)
            if c == 0:
                # 줄바꿈으로 넘어온 줄이 우연히 'ㆍ'로 시작한 경우(들여쓰기 없음 + 앞 줄이 칸 끝까지 참 + 지금 항목은 들여쓴 표시 줄에서 시작): 새 항목이 아니라 이어지는 줄
                wrapped = (m == "ㆍ" and cur[0] is not None and not raw.startswith(" ") and dwidth(prev_raw0.rstrip()) >= width - 8
                           and cur[0].first_raw.startswith(" "))
                if wrapped:
                    cur[0].add(n, t, raw, sep="" if cur[0].text[-1:] in "ㆍ·" else None)
                    flags_wrap.append(n)
                elif m or cur[0] is None:
                    o = Obj("item", n, t, raw, m)
                    o.first_raw = raw
                    o.group = len(groups) - 1
                    if m == "N)":
                        stack = []
                    types = [s.mtype for s in stack]
                    if m in types:
                        stack = stack[:types.index(m)]
                    elif m is None:
                        stack = []
                    o.depth = len(stack)
                    o.parent = stack[-1] if stack else None
                    if o.parent:
                        o.parent.children.append(o)
                    stack.append(o)
                    items.append(o)
                    objs.append(o)
                    cur[0] = o
                else:
                    cur[0].add(n, t, raw)
                prev_raw0 = raw
            elif c == 1:
                aligned = bool(m) and bool(r["cells"][0].strip()) and bool(marker(r["cells"][0].strip()))
                new = cur[1] is None or m == "o" or aligned or (m is not None and m == cur[1].mtype) or (m is None and blank[1] and cur[1].mtype is None)
                if new:
                    o = Obj("remedy", n, t, raw, m)
                    o.cell = cell_id[1]
                    o.row = ri
                    rems.append(o)
                    objs.append(o)
                    cur[1] = o
                else:
                    cur[1].add(n, t, raw)
            else:
                if cur[2] is None or m in ("*", "※"):
                    o = Obj("note", n, t, raw, m)
                    o.cell = cell_id[2]
                    notes.append(o)
                    objs.append(o)
                    cur[2] = o
                else:
                    cur[2].add(n, t, raw)
            blank[c] = False
    row_of_line = {r["line"]: ri for ri, r in enumerate(rows)}
    grp_of_row = {ri: gi for gi, g in enumerate(groups) for ri in g}
    # 해결기준 → 분쟁유형
    orphans_rem = []
    span = {id(it): {row_of_line[n] for n in it.lines} for it in items}
    late = []
    for o in rems:
        rs_ = {row_of_line[n] for n in o.lines}
        hit = [it for it in items if o.row in span[id(it)]]
        o.how = "start" if hit else "overlap"
        if not hit:  # 시작 줄이 빈 칸이면 줄이 가장 많이 겹치는 항목(세로 가운데 정렬로 한 줄 어긋난 경우)
            ov = [(len(rs_ & span[id(it)]), it) for it in items if rs_ & span[id(it)]]
            hit = [max(ov, key=lambda x: x[0])[1]] if ov else []
        if hit:
            hit[0].remedies.append(o)
        else:
            o.how = "near"
            late.append(o)
    for o in late:  # 겹치는 항목이 없음: 바로 위·아래 줄에서 시작한, 아직 기준이 없는 맨 끝 항목 → 없으면 가장 가까운 위쪽 항목
        near = [it for it in items if abs(row_of_line[it.lines[0]] - o.row) <= 1 and not it.remedies and not it.children]
        cand = [it for it in items if row_of_line[it.lines[0]] <= o.row]
        if near:
            near[0].remedies.append(o) if len(near) == 1 else min(near, key=lambda it: (row_of_line[it.lines[0]] < o.row, abs(row_of_line[it.lines[0]] - o.row))).remedies.append(o)
        elif cand:
            cand[-1].remedies.append(o)
        else:
            orphans_rem.append(o)
    for it in items:
        it.remedies.sort(key=lambda o: o.lines[0])
    by_group: dict[int, list[Obj]] = defaultdict(list)
    for it in items:
        by_group[it.group].append(it)
    for gi, its in by_group.items():
        rs = [(it, r) for it in its for r in it.remedies]
        if len(rs) == 1 and len(its) > 1 and rs[0][0] is not its[0]:
            rs[0][0].remedies.remove(rs[0][1])
            its[0].remedies.append(rs[0][1])
    # 해결기준 셀이 여러 묶음에 걸쳐 있고 기준이 없는 묶음 → 같은 셀의 기준을 함께 쓴다
    shared: dict[int, list[Obj]] = {}
    for cid, ris in rem_cell.items():
        gs = sorted({grp_of_row[ri] for ri in ris})
        cell_rems = [o for o in rems if o.cell == cid]
        if len(gs) > 1 and cell_rems:
            for gi in gs:
                if not any(it.remedies for it in by_group.get(gi, [])):
                    shared[gi] = cell_rems
    # 비고: 셀이 묶음 하나와 정확히 겹치면 행 비고
    bound: dict[int, list[Obj]] = defaultdict(list)
    table_notes = []
    for o in notes:
        ris = note_cell[o.cell]
        gs = {grp_of_row[ri] for ri in ris}
        if len(gs) == 1 and set(ris) == set(groups[next(iter(gs))]) and by_group.get(next(iter(gs))):
            bound[next(iter(gs))].append(o)
        else:
            table_notes.append(o)

    def has_rem(it: Obj) -> bool:
        return bool(it.remedies) or any(has_rem(c) for c in it.children)

    def fold(it: Obj) -> str:
        # 한 줄 밀림 의심 표(alt)에서는 기준 칸이 빈 하위 항목을 상위 항목의 괄호로 접지 않는다(12-03 저자 대조: 농업용기계 r01) — 따로 낸다
        kids = [fold(c) for c in it.children if not has_rem(c) and id(it) not in alt]
        return it.clean + (f" ({'; '.join(kids)})" if kids else "")

    def path(it: Obj) -> list[Obj]:
        p = []
        while it:
            p.append(it)
            it = it.parent
        return p[::-1]

    # 한 줄 밀림 의심(12-02): 상위 항목이 자기 줄에 기준을 갖고, 하위 항목 수 == 기준 수이며, 맨 끝 하위 항목에는 기준이 없다
    #   → 기준이 한 칸씩 위로 밀려 적힌 표일 수 있다. 자동으로 고치지 않고 '검토' 표시와 다른 해석(alt)을 남긴다.
    alt: dict[int, str] = {}
    for it in items:
        kids = [c for c in it.children if not c.children]
        if len(kids) < 2 or len(kids) != len(it.children) or len(it.remedies) != 1 or kids[-1].remedies:
            continue
        seq_r = it.remedies + [r for c in kids for r in c.remedies]
        if len(seq_r) != len(kids) or any(len(c.remedies) > 1 for c in kids):
            continue
        alt[id(it)] = "다른 해석(한 줄 밀림): 이 상위 항목에는 기준이 없고, 하위 항목이 차례로 — " + " / ".join(f"{c.clean} → {r.clean}" for c, r in zip(kids, seq_r))
        for c, r in zip(kids, seq_r):
            alt[id(c)] = f"다른 해석(한 줄 밀림): {c.clean} → {r.clean}"

    units = []
    for gi in sorted(by_group):
        its = by_group[gi]
        emitted = False
        for it in its:
            rs = it.remedies
            if not rs:
                continue
            anc = path(it)
            used = [x for x in anc if id(x) not in foreign] + list(rs)
            stackq = [c for c in it.children if not has_rem(c) and id(it) not in alt]
            while stackq:
                c = stackq.pop()
                used.append(c)
                stackq += c.children
            units.append({"kind": "row", "dispute": " > ".join([a.clean for a in anc[:-1]] + [fold(it)]),
                          "remedy": " / ".join(r.clean for r in rs), "notes": bound.get(gi, []), "objs": used,
                          "why": (["해결기준 줄이 어긋남(추정 연결)"] if any(getattr(r, "how", "start") != "start" for r in rs) else [])
                                 + (["한 줄 밀림 의심(두 해석 보존)"] if id(it) in alt else [])
                                 + (["이어지는 표: 상위 조건을 앞 표에서 가져옴"] if any(id(x) in foreign for x in anc) else []),
                          "alt": alt.get(id(it), ""), "gi": gi})
            emitted = True
        # 기준이 붙지 않은 항목(조상에도 후손에도 기준 없음)
        for it in its:
            if has_rem(it):
                continue
            if it.parent is not None and id(it.parent) not in foreign and (it.parent.remedies or not has_rem(it.parent)) and id(it.parent) not in alt:
                continue  # 기준이 있는 부모의 단위에 접혀 들어가거나, 기준 없는 부모와 함께 나간다
            used = [x for x in path(it) if id(x) not in foreign]
            stackq = list(it.children)
            while stackq:
                c = stackq.pop()
                used.append(c)
                stackq += c.children
            shifted = it.parent is not None and id(it.parent) in alt
            sh = [] if shifted else shared.get(gi, [])
            if shifted:
                used = [it]  # 조상은 형제 행에서 이미 쓰였다
            units.append({"kind": "row", "dispute": " > ".join([a.clean for a in path(it)[:-1]] + [fold(it)]),
                          "remedy": " / ".join(r.clean for r in sh), "notes": bound.get(gi, []), "objs": used + sh,
                          "why": (["한 줄 밀림 의심(두 해석 보존)", "해결기준 칸이 비어 있음"] if shifted else ["해결기준을 옆 묶음과 함께 씀"] if sh else ["해결기준 없는 분쟁유형"])
                                 + (["이어지는 표: 상위 조건을 앞 표에서 가져옴"] if any(id(x) in foreign for x in path(it)) else []), "alt": alt.get(id(it), "") if shifted else "", "gi": gi})
            emitted = True
        if not emitted and bound.get(gi):
            table_notes += bound[gi]
    per_group = Counter(u["gi"] for u in units)
    for u in units:
        if per_group[u["gi"]] > 2 and u["notes"]:
            u["notes"] = []
    for gi, n_ in per_group.items():
        if n_ > 2 and bound.get(gi):
            table_notes += bound[gi]
    table_notes.sort(key=lambda o: o.lines[0])
    for o in orphans_rem:
        units.append({"kind": "row", "dispute": "", "remedy": o.clean, "notes": [], "objs": [o], "why": ["분쟁유형 없는 해결기준"], "gi": -1})
    for o in table_notes:
        units.append({"kind": "note", "text": o.clean if o.mtype in ("*", "※") else o.text, "objs": [o], "why": []})
    for u in units:
        if u["kind"] == "row":
            u["objs"] = list(u["objs"]) + list(u["notes"])
    if flags_wrap:
        flags.append(f"wrap:{len(flags_wrap)}")
    return units, stack


def parse_free(sec: list, objs: list[Obj], flags: list[str], tabular_only: bool) -> list[dict]:
    """표 폭 전체에 걸친 글. 'ㅇ ※ □ < *'로 시작하는 줄에서 새 단위. 800자를 넘으면 하위 표시 줄에서 나눈다(머리 줄을 앞에 붙임)."""
    blocks: list[Obj] = []
    cur = None
    for n, t, raw, tab in sec:
        if not t:
            continue
        m = None if tab else marker(t)
        indent = len(raw) - len(raw.lstrip(" "))
        if cur is None or (not tabular_only and m in ("o", "※", "□", "<", "*") and indent <= 1):
            cur = Obj("free", n, t, raw, m)
            cur.rows = [(n, t, raw, m, tab)]
            blocks.append(cur)
            objs.append(cur)
        else:
            if tab or cur.rows[-1][4] or m:
                cur.add(n, t, raw, sep="\n")
            else:
                cur.add(n, t, raw)
            cur.rows.append((n, t, raw, m, tab))
    units = []
    for o in blocks:
        if len(o.text) <= 800:
            units.append({"kind": "free", "text": o.text, "objs": [o], "why": ["안쪽 표"] if any(r[4] for r in o.rows) else []})
            continue
        # 나누기: 머리 줄 + 하위 표시가 있는 줄 경계로 600자 안팎
        parts = o.text.split("\n")
        head = parts[0] if len(parts[0]) <= 120 else ""
        chunk, size, first = [], 0, True
        for p in parts:
            if size + len(p) > 650 and chunk:
                units.append({"kind": "free", "text": "\n".join(chunk), "head": "" if first else head, "objs": [o], "why": ["긴 글을 나눔"]})
                chunk, size, first = [], 0, False
            chunk.append(p)
            size += len(p)
        if chunk:
            units.append({"kind": "free", "text": "\n".join(chunk), "head": "" if first else head, "objs": [o], "why": ["긴 글을 나눔"]})
    return units


def parse_outside(lines: list[dict], idx: list[int], objs: list[Obj]) -> list[dict]:
    """표 밖 줄. 소제목(옛 label 마디와 같은 줄, '< … >')은 구조 정보로만 두고, 나머지는 글 단위."""
    units, cur = [], None
    for n in idx:
        raw = lines[n]["text"]
        t = raw.strip()
        if not t:
            cur = None if cur is not None and cur.kind == "heading" else cur
            continue
        segs = [norm(s) for s in lines[n]["label"].split(" > ")]
        is_head = norm(t) in segs or re.fullmatch(r"<\s*.+\s*>", t) or n < 2
        if is_head:
            objs.append(Obj("heading", n, t))
            cur = None
            continue
        box = bool(set(t) & BOX)
        if box:
            t = " │ ".join(c.strip() for c in re.split(f"[{''.join(BOX)}]+", t) if c.strip())
            if not t:
                continue
        m = marker(t)
        new = cur is None or t.startswith("【") or (re.match(r"^\d+\.\s", raw) and not box) or len(cur.text) > 700
        if new:
            cur = Obj("text", n, t, raw, m)
            cur.box = box
            objs.append(cur)
            units.append({"kind": "text", "obj": cur})
        else:
            cur.add(n, t, raw, sep="\n")
            cur.box = cur.box or box
    return [{"kind": "text", "text": u["obj"].text, "objs": [u["obj"]], "why": ["안쪽 표"] if u["obj"].box else []} for u in units]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true", help="표본 대조 시트 2차(12-02): 1차 표본의 표 4·7·19 + 1차에 없던 표 20개(시드 20261202) → data/stdg_restore_sample2.csv. 1차 시트는 stdg_restore_sample_1130.csv로 보존")
    a = ap.parse_args()
    corpus, lines = load_lines()
    items = {}
    with (DATA / "item_categories.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for lab in r["b2_labels"].split(" | "):
                items[lab] = r["item_id"]
    # 표 구간
    tabs, cur, outside = [], None, []
    for i, l in enumerate(lines):
        t = l["text"]
        if cur is None and t.startswith("┏"):
            cur = i
        elif cur is not None and t.startswith("┗"):
            tabs.append((cur, i))
            cur = None
        elif cur is None:
            outside.append(i)
    segments = []  # (시작 줄, 종류, 결과)
    prev_res, prev_key = None, None
    n_inherit = 0
    for a_, b_ in tabs:
        # 이어지는 표('… (3-2)'처럼 번호가 2 이상이고 앞 표와 품목 label이 같음): 앞 표 끝에서 열려 있던 상위 항목을 물려준다
        tl = next((lines[n]["text"] for n in range(a_ + 1, min(a_ + 3, b_)) if lines[n]["text"].startswith("┃")), "")
        mcont = re.search(r"\(\s*(\d+)\s*\.?\s*[-－]\s*(\d+)\s*\)\s*┃?\s*$", tl.rstrip())
        key = lines[a_]["label"]
        inherit = prev_res["stack"] if (mcont and int(mcont.group(2)) >= 2 and prev_res is not None and prev_key == key and prev_res.get("stack")) else None
        n_inherit += bool(inherit)
        res = parse_table(lines, a_, b_, inherit)
        segments.append((a_, "table", res))
        prev_res, prev_key = res, key
    run = []
    for i in outside + [10 ** 9]:
        if run and i != run[-1] + 1:
            objs: list[Obj] = []
            segments.append((run[0], "outside", {"objs": objs, "units": parse_outside(lines, run, objs), "flags": [], "a": run[0], "b": run[-1], "title": None}))
            run = []
        run.append(i)
    segments.sort(key=lambda s: s[0])

    # ---- 검증 ① 글자 보존(구간별)
    bad = []
    for start, kind, res in segments:
        src = Counter()
        for n in range(res["a"], res["b"] + 1):
            src += chars(lines[n]["text"])
        got = Counter()
        for o in res["objs"]:
            got += chars(o.text)
        if src != got:
            bad.append((start, kind, dict(src - got), dict(got - src)))
    total_src = sum((chars(l["text"]) for l in lines), Counter())
    total_got = sum((chars(o.text) for _, _, r in segments for o in r["objs"]), Counter())

    # ---- 단위 만들기
    seq: dict[tuple[str, str], int] = defaultdict(int)
    new_units, map_rows = [], []
    structure = Counter()
    low_tables = set()
    for ti, (start, kind, res) in enumerate(segments):
        title = res["title"]
        tname = re.sub(r"\s*\(\s*\d+\s*\.?\s*[-－]\s*\d+\s*\)\s*$", "", title.text).strip() if title else ""
        if not tname and kind == "table" and res["has_header"]:
            tname = lines[start]["label"].split(" > ")[-1].strip()
        if [f for f in res["flags"] if not f.startswith("wrap:")]:
            low_tables.add(start)
        for u in res["units"]:
            first = min(n for o in u["objs"] for n in o.lines)
            last = max(n for o in u["objs"] for n in o.lines)
            label = lines[first]["label"]
            item = items.get(label.split(" > ")[-1], "")
            key = item or "x"
            letter = "r" if u["kind"] == "row" else "n"
            seq[(key, letter)] += 1
            uid = f"stdr-{key}-{letter}{seq[(key, letter)]:02d}" if item else f"stdr-x-{letter}{seq[(key, letter)]:03d}"
            why = list(u["why"]) + (["표 구조 예외"] if [f for f in res["flags"] if not f.startswith("wrap:")] else [])
            if u["kind"] == "row":
                note = " ".join(o.clean if o.mtype in ("*", "※") else o.text for o in u["notes"])
                text = f"[{tname}] {u['dispute']}" + (f" → {u['remedy']}" if u["remedy"] else "") + (f" (비고: {note})" if note else "")
                d, r_, nt = u["dispute"], u["remedy"], note
            else:
                head = u.get("head", "")
                body = (head + "\n" if head else "") + u["text"]
                pre = f"[{tname}] " + ("비고 — " if u["kind"] == "note" else "") if tname else ""
                text = pre + body
                d, r_, nt = "", "", body
            old = sorted({lines[n]["old"] for o in u["objs"] for n in o.lines}, key=lambda x: int(x.rsplit("-", 1)[1]))
            new_units.append({"unit_id": uid, "label": label, "text": text})
            u["uid"], u["text_out"] = uid, text
            structure[u["kind"]] += 1
            map_rows.append({"new_id": uid, "종류": {"row": "기준 행", "note": "표 비고", "free": "표 안 글", "text": "표 밖 글"}[u["kind"]],
                             "item_id": item, "label": label, "업종(표 제목)": tname, "분쟁유형": d, "해결기준": r_, "비고·글": nt,
                             "원문 줄 시작": first, "원문 줄 끝": last, "old_ids": " ".join(old),
                             "파서 신뢰도": "검토" if why else "높음", "사유": "; ".join(dict.fromkeys(why)), "다른 해석": u.get("alt", ""), "reviewer": "claude(AI 파서)"})
    # ---- 검증 ② 조각이 단위에 들어 있는가
    missing = []
    for start, kind, res in segments:
        blob = "".join(norm(u["text_out"]) for u in res["units"])
        for o in res["objs"]:
            if o.kind in ("title", "header", "heading"):
                continue
            for piece in o.src:
                if norm(piece) and norm(piece) not in blob:
                    # 표시를 뗀 경우: 표시를 뺀 나머지가 있는지
                    rest = norm(piece)
                    for name, rx in MARKERS:
                        rest2 = norm(rx.sub("", piece.strip(), count=1))
                        if rest2 != rest and rest2 in blob:
                            rest = ""
                            break
                    if rest:
                        missing.append((start, o.kind, piece[:50]))
    # ---- 검증 ③ 구조 수
    raw_n = raw_o = 0
    for a_, b_ in tabs:
        res = next(r for s, k, r in segments if s == a_)
        if not res["has_header"]:
            continue
        for n in range(a_, b_):
            t = lines[n]["text"]
            cells = re.split("[┃│]", t[1:]) if t.startswith("┃") else [("" if isb else s) for isb, s in split_rule(t)]
            if len(cells) >= 3 and (t.startswith("┃") and len([c for c in cells if c or True]) in (3, 4) or not t.startswith("┃")):
                if len(cells) > 4:
                    continue
                if re.match(r"^\d+\)", cells[0].strip()):
                    raw_n += 1
                if len(cells) >= 2 and re.match(r"^(?:[ㅇ○]|[oO](?![A-Za-z]))\s*\S", cells[1].strip()):
                    raw_o += 1
    got_n = sum(1 for _, _, r in segments for o in r["objs"] if o.kind == "item" and o.mtype == "N)")
    got_o = sum(1 for _, _, r in segments for o in r["objs"] if o.kind == "remedy" and o.mtype == "o")
    ref = Counter()
    for _, _, r in segments:
        for u in r["units"]:
            for o in u["objs"]:
                ref[id(o)] += 1
    unref = [(s, o.kind, o.text[:40]) for s, _, r in segments for o in r["objs"] if o.kind not in ("title", "header", "heading") and not ref[id(o)]]

    # ---- 저장
    v2 = json.loads(json.dumps(corpus))
    doc = next(d for d in v2["documents"] if d["doc_id"] == "stdg-b2")
    doc["superseded_units"] = doc["units"]
    doc["units"] = new_units
    v2["_note"] = (v2.get("_note", "") + " | v2(11-30): stdg-b2 표 복원(kg/restore_annex.py). 옛 조각은 superseded_units에 보존, 적재하지 않음.").strip(" |")
    assert len({u["unit_id"] for u in new_units}) == len(new_units)
    (DATA / "legal_corpus_v2.json").write_text(json.dumps(v2, ensure_ascii=False, indent=1), encoding="utf-8")
    with (DATA / "stdg_restore_map.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(map_rows[0]))
        w.writeheader()
        w.writerows(map_rows)

    n_tab = len(tabs)
    hdr = sum(1 for _, k, r in segments if k == "table" and r["has_header"])
    print(f"원문 줄 {len(lines)}, 옛 단위 {len(doc['superseded_units'])} → 새 단위 {len(new_units)} "
          f"(기준 행 {structure['row']}, 표 비고 {structure['note']}, 표 안 글 {structure['free']}, 표 밖 글 {structure['text']})")
    print(f"표 {n_tab}(머리행 있는 표 {hdr}, 수치 표 {n_tab - hdr}), 구조 예외가 있는 표 {len(low_tables)}, 앞 표의 상위 항목을 물려받은 표 {n_inherit}, "
          f"줄바꿈으로 본 'ㆍ' 시작 줄 {sum(int(f.split(':')[1]) for _, _, r in segments for f in r['flags'] if f.startswith('wrap:'))}")
    print(f"① 글자 보존: 전체 {'일치' if total_src == total_got else '불일치'} (글자 {sum(total_src.values())} vs {sum(total_got.values())}), 어긋난 구간 {len(bad)}")
    for x in bad[:10]:
        print("   ", x)
    print(f"② 단위에 없는 조각 {len(missing)}, 어느 단위에도 연결되지 않은 조각 {len(unref)}")
    for x in (missing + unref)[:10]:
        print("   ", x)
    print(f"③ 구조 수: 원문 'N)' 줄 {raw_n} vs 파서 번호 항목 {got_n} / 원문 'o·ㅇ' 줄 {raw_o} vs 파서 해결기준 항목 {got_o}")
    conf = Counter(r["파서 신뢰도"] for r in map_rows)
    why = Counter(w for r in map_rows for w in r["사유"].split("; ") if w)
    print(f"파서 신뢰도: {dict(conf)}  사유: {dict(why)}")
    lens = sorted(len(u["text"]) for u in new_units)
    print(f"단위 길이: 중앙값 {lens[len(lens) // 2]}, 최대 {lens[-1]}, 600자 초과 {sum(x > 600 for x in lens)}")
    no_item = sum(1 for r in map_rows if not r["item_id"])
    print(f"품목 id 없는 단위 {no_item}")

    if a.sheet:
        rng = random.Random(20261202)
        cand = [(s, r) for s, k, r in segments if k == "table" and r["has_header"]]
        tn = lambda s, r: r["title"].text if r["title"] else lines[s]["label"].split(" > ")[-1]
        with (DATA / "stdg_restore_sample_1130.csv").open(encoding="utf-8-sig") as f:
            first = [(r["표 번호"], r["원문 표(줄 그대로)"]) for r in csv.DictReader(f)]
        src_of = lambda r: "\n".join(lines[n]["text"] for n in range(r["a"], r["b"] + 1))
        old_src = {t for _, t in first}
        redo = [(f"1차 {k}", next(x for x in cand if src_of(x[1]) == t)) for k, t in first if k in ("4", "7", "19")]
        rest = [x for x in cand if src_of(x[1]) not in old_src]
        picked = redo + [(str(k), x) for k, x in enumerate(sorted(rng.sample(rest, 20), key=lambda x: x[0]), 1)]
        with (DATA / "stdg_restore_sample2.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["표 번호", "표 제목", "원문 표(줄 그대로)", "복원 단위(new_id: 본문)", "단위 수", "파서 표시", "다른 해석(파서가 남긴 것)", "저자 판정(y/n)", "메모"])
            for k, (s, r) in picked:
                out = "\n".join(f"{u['uid']}: {u['text_out']}" for u in r["units"])
                marks = "; ".join(dict.fromkeys(w_ for u in r["units"] for w_ in u["why"])) or "없음"
                alts = "\n".join(f"{u['uid']}: {u['alt']}" for u in r["units"] if u.get("alt"))
                w.writerow([k, tn(s, r), src_of(r), out, len(r["units"]), marks, alts, "", ""])
        print(f"표본 시트 data/stdg_restore_sample2.csv: 표 {len(picked)}개 (1차의 표 4·7·19 + 새 표 20, 1차 표본과 겹침 없음)")
    return 0 if total_src == total_got and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
