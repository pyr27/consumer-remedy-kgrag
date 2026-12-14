#!/usr/bin/env python3
"""공유용 내보내기 폴더를 만든다 (12-04 저자 지시). git 기록 없이, **허용 목록에 있는 파일만** 복사한다. 모델 호출 없음.

    python scripts/export_public.py --out ../consumer-remedy-kgrag-public [--report docs/export_report_1204.md]

하는 일
 1. 허용 목록(ALLOW_*)에 맞는 파일만 복사한다. 목록에 없는 것은 복사하지 않는다(제외 목록 방식이 아니다).
 2. 평가 자료 가림: 평가 문항(질문·배경·기준 답)과 요점표의 문장이 들어 있는 곳을 찾는다.
    - docs 문서: 내보내기 사본에서 그 구간을 '[평가 자료 가림: <문항 id>]'로 바꾼다(원본은 그대로). 위치는 보고서에 파일·줄 번호로 적는다.
    - 최종 평가 세트에만 있는 문항 id가 나오는 줄은 줄 전체를 가린다.
    - 코드 파일에서 걸리면 그 파일은 내보내지 않고 보고서에 적는다.
    찾는 방법: 평가 자료의 글자 14개 연속 조각(공백 제외) 가운데 법령 말뭉치에는 없는 것과 겹치는 구간이 20자 이상 이어지는 곳.
 3. 평가 문항 목록: 문항 id·출처·정답 unit_id만 담은 CSV를 새로 만든다(개발 42·보류 28. 최종 세트는 만들지 않는다).
 4. 비밀값 검사: 내보낸 폴더 전체에서 키 형태 문자열, 이 PC의 환경변수에 든 키 값과 같은 문자열, 이메일 주소를 찾아 **파일·줄 번호·종류만** 적는다(값은 출력하지 않는다).
 5. --init이면 그 폴더에서 git init까지 한다(커밋·원격 연결·push는 하지 않는다).
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ── 허용 목록 ────────────────────────────────────────────────────────────────
ALLOW_CODE = ["*.py", "kg/*.py", "pipeline/*.py", "rag/*.py", "analyze/*.py", "app/*.py", "scripts/*.py"]
ALLOW_ENV = ["LICENSE", "requirements.txt", "docker-compose.yml", ".env.example", "chainlit.md", "public/icon.svg"]
ALLOW_DOCS = ["docs/RESULTS.md", "docs/COSTS.md", "docs/grader_v3.md", "docs/retrieval_v2.md", "docs/clarify_v1.md", "docs/clarify_supp_design.md",
              "docs/item_route_proposal_1205.md", "docs/item_route_diag_1205.md", "docs/item_route_diag_i4_1205.md", "docs/miss_causes_1204.md",
              "docs/point_checks_1204.md", "docs/prompt_p1_draft.md", "docs/report_outline_v0.md", "docs/stdg_blank_formulas.md", "docs/stdg_join_errors_1203.md",
              "docs/stdg_restore_review.md", "docs/unused_points_1205.md", "docs/unused_points_o1_1205.md",
              # 12-12 최종 결과(저자 지시)
              "docs/analysis_paper_numbers_B.md", "docs/analysis_paper_numbers.md", "docs/analysis_conditions.md", "docs/final_conditions.md",
              "docs/cases_failure_analysis.md", "docs/fallback_sim.md", "docs/quote_v1.md",
              "docs/analysis_robustness.md"]  # 12-12 강건성 분석
# 결과 표: results/paper/만(12-12)
ALLOW_RESULTS = ["results/paper/*.csv", "results/paper/judge_compare_B_C2.md"]
# 법령·고시·공공데이터에서 만든 자료와 단가표, AI가 쓴 데모 질문
ALLOW_DATA = ["data/pricing.yaml", "data/categories.csv", "data/item_categories.csv", "data/item_aliases_i4.csv", "data/clarify_catalog.csv",
              "data/procedure_rules.csv", "data/agency_guide.csv", "data/edges.csv", "data/stdg_restore_map.csv",
              "data/legal_corpus.json", "data/legal_corpus_v2.json", "data/admrul_corpus.json", "data/law_annex_corpus.json", "data/std_kca.json",
              "data/demo/demo_questions.jsonl"]
RENAME = {"docs/README_PUBLIC_DRAFT.md": "README.md",  # 12-12: 지난 초안 문서는 docs/archive/로
          "docs/ISSUES_DRAFT.md": "docs/archive/ISSUES_DRAFT.md", "docs/report_outline_v0.md": "docs/archive/report_outline_v0.md", "docs/STATUS_1204.md": "docs/archive/STATUS_1204.md"}  # 공개용 README 초안은 내보내기 폴더의 README.md가 된다
# 허용 목록에 걸려도 내보내지 않는 것(평가 자료를 다루는 일회성 스크립트 등은 가림 검사에서 따로 걸러진다)
NEVER = ["*__pycache__*", "*.pyc"]
# 가림 검사에 걸려도 내보내는 파일과 그 이유(검토한 것만 올린다)
KEEP_DESPITE_HIT = {  # 12-12 검토: 아래 다섯은 평가 자료에서 옮긴 것이 아니다(겹침의 방향이 반대이거나 일반 문구)
    "evaluate_v2.py": "생성 프롬프트의 예시 문장 한 구절을 답변 몇 개(kca_0330 등, 4개 이하)가 그대로 따라 썼다 — 프롬프트가 먼저다",
    "analyze/gen_noretrieval.py": "evaluate_v2.py와 같은 프롬프트 예시 문장",
    "pipeline/nodes.py": "프롬프트의 예시 문장(청약철회 기간을 풀어 쓴 한 문장)이 새 세트 요점 하나와 같다 — 법 조문을 풀어 쓴 일반 문장이고 nodes.py(11-21)가 새 세트(12-05)보다 먼저다",
    "app/test_display.py": "조항 인용 표기와 근거 층위 표시 형식이 답변과 같다 — 화면 시험용 고정 문자열",
    "scripts/collect_kca_cases.py": "소비자원 누리집 주소 조각이 절차 FAQ 한 문항과 겹친다",
    "data/eval/question_ids_cases.csv": "사례 URL의 소비자원 주소 조각이 절차 FAQ 한 문항과 겹친다",
    "data/item_aliases_i4.csv": "자동차 품목 별칭 한 구절이 기준 답(kca_0372)과 겹친다 — 고시 행 제목(stdr-item-04-05-r05~r09)에서 괄호 '(부품보유기간 이내)'를 뺀 문구이고 평가 문항에서 옮긴 것이 아니다"}
EVAL_SETS = {"dev": "questions_faq.jsonl", "heldout": "questions_heldout.jsonl", "final": "questions_final.jsonl", "cases": "questions_cases.jsonl"}  # final·cases: 12-12(평가 끝)
EVAL_TEXT_FILES = ["questions_faq.jsonl", "questions_heldout.jsonl", "questions_final.jsonl", "questions_cases.jsonl", "questions_proc.jsonl", "questions_routing.jsonl", "questions_oos.jsonl"]
ANSWER_MAX_DF = 5  # 답변 원문: 5개 이상 답변에 나오는 조각은 프롬프트가 시킨 상투 문구로 보고 검사에서 뺀다(12-12)
GITIGNORE = ".env\n__pycache__/\nraw/\nresults/*\n!results/paper/\ndata/embedding_cache.jsonl\ndata/v2/\n.files/\n*.zip\n"
K, MINRUN = 14, 20

SECRET_PATTERNS = [("OpenAI 키 형태(sk-)", r"sk-[A-Za-z0-9_\-]{20,}"), ("Anthropic 키 형태(sk-ant-)", r"sk-ant-[A-Za-z0-9_\-]{10,}"), ("Google 키 형태(AIza)", r"AIza[0-9A-Za-z_\-]{30,}"),
                   ("GitHub 토큰 형태", r"gh[pousr]_[A-Za-z0-9]{30,}"), ("AWS 키 형태", r"AKIA[0-9A-Z]{16}"),
                   ("법제처 OC 값이 붙은 요청(OC=값)", r"[?&]OC=(?!\{|\$|<|\"|'|%s|oc\b|OC\b)[A-Za-z0-9_]{4,}"), ("--oc 뒤에 값", r"--oc[ =](?!\$|<|\{|…|\.\.\.)[A-Za-z0-9_]{6,}"),
                   ("비밀번호·키 대입", r"(?i)(password|passwd|secret|api[_-]?key|token)\s*[:=]\s*[\"'][^\"'\s]{6,}[\"']"), ("Neo4j 인증 값", r"NEO4J_(AUTH|PASSWORD)\s*[:=]\s*(?!neo4j/\$\{NEO4J_PASSWORD\}\s*$|change-me\s*$|<)\S+"),
                   ("이메일 주소", r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
                   ("로컬 경로(사용자 폴더)", r"(?i)([a-z]:[\\/]+us" + r"ers[\\/]+[^\\/\s]+|/c/us" + r"ers/[^/\s]+|/ho" + r"me/[^/\s]+|App" + r"Data[\\/])")]  # 12-12
ENV_NAMES = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "LAW_OC", "NEO4J_PASSWORD"]


# ── 요점 id 옆 가림(12-13 리뷰 반영) ─────────────────────────────────────────
# 요점 id(kca_NNNN-pN, kcase_NNN-pN; 새 세트 분석 문서에서는 'NNN-pN'도)가 든 표 행은 칸마다 짧은 라벨·조문 ID·말뭉치 원문 인용만 남기고
# 나머지(요점 문장·답변 인용·판정 이유)는 길이와 상관없이 가린다. 평가 id(문항·요점)가 든 줄의 따옴표 인용은 말뭉치 원문이 아니면 가린다.
PID_RE = re.compile(r"(kca_\d{4}|kcase_\d{3})-p\d+")
BARE_PID_RE = re.compile(r"(?<![\w\-])(\d{3})-p(\d+)(?![\w])")  # cases_failure_analysis.md의 '694-p4' 표기
BARE_PID_FILES = {"docs/cases_failure_analysis.md"}
QID_RE = re.compile(r"(?<![\w])(kca_\d{4}|kcase_\d{3})(?![\d])")
UNIT_RE = re.compile(r"(?<![\w\-])(?:ecomg|ecom|enf|doorenf|door|term|consenf|cons|instenf|inst|stdr|stdg|std|contfee)-[A-Za-z0-9_\-]+")
QUOTE_RE = re.compile(r"\"([^\"]+)\"|“([^”]+)”|'([^'\n]+)'|‘([^’]+)’")
MASK_RE = re.compile(r"\[평가 자료 가림: [^\]]*\]")
HANGUL = re.compile(r"[가-힣]")
LABEL_MAX = 15  # 이 길이(공백 제외) 이하의 칸은 라벨로 본다(판정·분류·유형 등)
LEGAL_TEXT = ""  # 말뭉치 원문(공백 제거, 문서 구분자 \x00) — load_eval_index가 채운다


def legal_ok(text: str) -> bool:
    """조문 ID·꾸밈을 지운 나머지가 모두 말뭉치 원문의 일부인가('…'로 끊은 조각 단위)."""
    t = UNIT_RE.sub("…", MASK_RE.sub("…", text))
    t = re.sub(r"[`*\[\]()「」『』\"“”‘’]", "…", t)  # 꾸밈·괄호에서 끊어 조각마다 대조한다
    for seg in re.split(r"…|\.\.\.|·{2,}", t):
        s = re.sub(r"\s+", "", seg).strip(".,;:·-—→ ")
        if HANGUL.search(s) and s not in LEGAL_TEXT:
            return False
    return True


def mask_quotes(line: str, label: str) -> tuple[str, int]:
    """인라인 코드(`...`) 밖의 따옴표 인용만 본다(코드 안의 빈 따옴표 ""가 짝을 어긋나게 했다)."""
    parts = re.split(r"(`[^`]*`)", line)
    tot = 0
    for i in range(0, len(parts), 2):
        parts[i], k = _mask_quotes(parts[i], label)
        tot += k
    return "".join(parts), tot


def _mask_quotes(line: str, label: str) -> tuple[str, int]:
    n = 0

    def rep(m):
        nonlocal n
        raw = next(g for g in m.groups() if g is not None)
        body = MASK_RE.sub("", raw)
        partly = bool(MASK_RE.search(raw)) and bool(HANGUL.search(body))  # 일부만 가려진 인용은 통째로
        if m.group(0)[0] in "'‘" and len(re.sub(r"\s", "", body)) <= 10 and not partly:
            return m.group(0)  # 짧은 작은따옴표 용어('총비용' 등)는 둔다
        if not partly and (not HANGUL.search(body) or legal_ok(body)):
            return m.group(0)
        n += 1
        q = m.group(0)[0]
        before = [x.group(0) for x in re.finditer(r"(kca_\d{4}|kcase_\d{3})(-p\d+)?", line[:m.start()])]
        return f"{q}[평가 자료 가림: {before[-1] if before else label}]{m.group(0)[-1]}"  # 인용 바로 앞의 id
    return QUOTE_RE.sub(rep, line), n


def cell_safe(cell: str) -> bool:
    t = QUOTE_RE.sub(lambda m: " " if legal_ok(next(g for g in m.groups() if g is not None)) else m.group(0), cell)
    t = UNIT_RE.sub(" ", MASK_RE.sub(" ", PID_RE.sub(" ", BARE_PID_RE.sub(" ", t))))
    t = re.sub(r"[`*]", "", t)
    return len(re.sub(r"\s", "", t)) <= LABEL_MAX or not HANGUL.search(t) or legal_ok(t)


def heading_ctx(line: str, src: str, ctx: str) -> str:
    """제목 줄이면 그 제목의 첫 id(없으면 빈 값)로 바꾸고, 아니면 그대로."""
    if line.startswith("#"):
        ids = pids_in(line, src) + [m.group(1) for m in QID_RE.finditer(line)]
        return ids[0] if ids else ""
    return ctx


def pids_in(line: str, src: str) -> list[str]:
    out = [m.group(0) for m in PID_RE.finditer(line)]
    if src in BARE_PID_FILES:
        out += [f"kcase_{m.group(1)}-p{m.group(2)}" for m in BARE_PID_RE.finditer(line)]
    return out


def point_mask(line: str, src: str, ctx: str = "") -> tuple[str, int]:
    """요점 id·문항 id가 든 줄을 가린다. ctx = 줄이 속한 제목의 id(제목에 id가 있으면 그 절의 인용도 가린다). (바뀐 줄, 가린 칸·인용 수)."""
    pids = pids_in(line, src)
    qids = [m.group(1) for m in QID_RE.finditer(line)]
    if not pids and not qids:
        return mask_quotes(line, ctx) if ctx else (line, 0)
    label = pids[0] if pids else qids[0]
    n = 0
    if pids and line.lstrip().startswith("|"):
        cells = line.split("|")
        for k in range(1, len(cells) - 1):
            c = cells[k]
            if cell_safe(c):
                cells[k], m = mask_quotes(c, label)
                n += m
                continue
            keep = pids_in(c, src)
            units = list(dict.fromkeys(UNIT_RE.findall(c)))
            cells[k] = " " + " ".join(keep + [f"[평가 자료 가림: {keep[0] if keep else label}]"]) + (f" (ID: {' '.join(units)})" if units else "") + " "
            n += 1
        return "|".join(cells), n
    return mask_quotes(line, label)


def strip_ws(s: str) -> tuple[str, list[int]]:
    """공백을 뺀 글과, 뺀 글의 각 글자가 원래 글의 몇 번째였는지."""
    idx = [i for i, ch in enumerate(s) if not ch.isspace()]
    return "".join(s[i] for i in idx), idx


def shingles(s: str):
    t = re.sub(r"\s+", "", s)
    return (t[i:i + K] for i in range(max(0, len(t) - K + 1)))


def load_eval_index() -> tuple[dict[str, str], set[str]]:
    """평가 자료의 조각 → 문항 id, 최종 세트에만 있는 id 집합."""
    v2 = ROOT / "data" / "v2"
    idx: dict[str, str] = {}
    ids: dict[str, set] = {}
    for f in EVAL_TEXT_FILES:
        p = v2 / f
        if not p.exists():
            continue
        ids[f] = set()
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            q = json.loads(line)
            ids[f].add(q["id"])
            for k in ("question", "background", "answer"):
                for sh in shingles(str(q.get(k) or "")):
                    idx.setdefault(sh, q["id"])
    for p in sorted(v2.glob("points_*.csv")):
        with p.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                qid = r.get("qid") or re.sub(r"-p\d+$", "", r.get("point_id", ""))  # 12-13: [:8]은 kcase id를 잘랐다
                for k, val in r.items():
                    if k and ("요점" in k or "원문" in k or "답" in k) and val and len(val) >= MINRUN:
                        for sh in shingles(val):
                            idx.setdefault(sh, r.get("point_id") or qid)
    # 답변 원문(12-12): 저장된 실행의 model_answer. 상투 문구는 ANSWER_MAX_DF로 거른다
    ans_df: dict[str, list] = {}
    for f in sorted((ROOT / "results" / "v2").glob("run_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for r in (d if isinstance(d, list) else []):
            if isinstance(r, dict) and r.get("model_answer"):
                for sh in set(shingles(r["model_answer"])):
                    e = ans_df.get(sh)
                    if e is None:
                        ans_df[sh] = [1, "답변:" + str(r.get("id", ""))]
                    else:
                        e[0] += 1
    for sh, (n, lab) in ans_df.items():
        if n < ANSWER_MAX_DF:
            idx.setdefault(sh, lab)
    del ans_df
    global LEGAL_TEXT
    legal: set[str] = set()
    texts: list[str] = []

    def walk(o):
        if isinstance(o, str):
            texts.append(re.sub(r"\s+", "", o))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for f in ("legal_corpus.json", "legal_corpus_v2.json", "admrul_corpus.json", "std_kca.json", "law_annex_corpus.json"):
        p = ROOT / "data" / f
        if p.exists():
            legal.update(shingles(p.read_text(encoding="utf-8")))
            d = json.loads(p.read_text(encoding="utf-8"))
            walk(d)
            for doc in d.get("documents", []) if isinstance(d, dict) else []:
                for u in doc.get("units", []):
                    legal.update(shingles(u.get("text", "")))
    LEGAL_TEXT = "\x00".join(texts)
    for sh in list(idx):
        if sh in legal:
            del idx[sh]
    final_only: set[str] = set()  # 12-12: 최종 평가가 끝나 문항 id는 싣는다(문장·기준 답·요점·답변 원문만 가린다)
    return idx, final_only


def find_spans(line: str, idx: dict[str, str]) -> list[tuple[int, int, str]]:
    """줄 안에서 평가 자료와 겹치는 구간 [(시작, 끝, 문항 id)] — 원래 글의 위치."""
    t, pos = strip_ws(line)
    if len(t) < MINRUN:
        return []
    hit = [idx.get(t[i:i + K]) for i in range(len(t) - K + 1)]
    spans, i = [], 0
    while i < len(hit):
        if hit[i]:
            j = i
            while j + 1 < len(hit) and hit[j + 1]:
                j += 1
            if (j + K) - i >= MINRUN:
                spans.append((pos[i], pos[j + K - 1] + 1, Counter(h for h in hit[i:j + 1]).most_common(1)[0][0]))
            i = j + 1
        else:
            i += 1
    return spans


def collect() -> list[tuple[str, str]]:
    tracked = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.split("\n")
    tracked = [t for t in tracked if t]
    out = []
    for t in tracked + [f for f in list(RENAME) + ALLOW_DOCS + ["scripts/export_public.py"] if f not in tracked and (ROOT / f).exists()]:
        if any(fnmatch.fnmatch(t, n) for n in NEVER):
            continue
        if t in RENAME:
            out.append((t, RENAME[t]))
        elif t in ALLOW_ENV or t in ALLOW_DOCS or t in ALLOW_DATA or any(fnmatch.fnmatch(t, pat) and t.count("/") == pat.count("/") for pat in ALLOW_CODE + ALLOW_RESULTS):
            out.append((t, t))
    return sorted(set(out)), tracked


def env_values() -> dict[str, str]:
    vals = {n: os.environ.get(n, "") for n in ENV_NAMES}
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            for n in ENV_NAMES:
                try:
                    vals[n] = vals[n] or winreg.QueryValueEx(k, n)[0]
                except OSError:
                    pass
    except ImportError:
        pass
    envf = ROOT / ".env"
    if envf.exists():
        for line in envf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                n, v = line.split("=", 1)
                if len(v.strip()) >= 6:
                    vals[".env:" + n.strip()] = v.strip().strip("\"'")
    return {n: v for n, v in vals.items() if v and len(v) >= 6}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="docs/export_report_1212.md")
    ap.add_argument("--init", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if ROOT in out.parents or out == ROOT:
        sys.exit("[중단] 내보내기 폴더는 작업 저장소 밖이어야 한다")
    if out.exists():
        if (out / ".git").exists() and any((out / ".git" / "refs" / "heads").glob("*")):
            sys.exit("[중단] 내보내기 폴더에 이미 커밋이 있다 — 직접 확인한 뒤 지우고 다시 실행")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files, tracked = collect()
    idx, final_only = load_eval_index()
    fin_re = re.compile("|".join(sorted(map(re.escape, final_only)))) if final_only else None
    masked, dropped, final_lines, copied, kept, point_masked = [], [], [], [], [], []
    for src, dst in files:
        p = ROOT / src
        if p.suffix in (".py", ".md", ".csv", ".jsonl", ".yaml", ".yml", ".txt", ".example") and not src.startswith("data/legal") and src not in ("data/admrul_corpus.json", "data/std_kca.json", "data/edges.csv"):
            lines = p.read_text(encoding="utf-8-sig" if p.suffix == ".csv" else "utf-8").split("\n")
            if p.suffix == ".md":  # 12-13: 요점 id 옆 칸·인용 가림을 먼저
                ctx = ""
                for n, l in enumerate(lines):
                    ctx = heading_ctx(l, src, ctx)
                    nl, k = point_mask(l, src, ctx)
                    if k:
                        lines[n] = nl
                        point_masked.append((src, n + 1, k))
            hits = [(n, find_spans(l, idx)) for n, l in enumerate(lines, 1)]
            hits = [(n, s) for n, s in hits if s]
            fl = [n for n, l in enumerate(lines, 1) if fin_re and fin_re.search(l)]
            if (hits or fl) and p.suffix != ".md":
                if src in KEEP_DESPITE_HIT:
                    kept.append((src, [n for n, _ in hits]))
                    (out / dst).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, out / dst)
                    copied.append(dst)
                    continue
                dropped.append((src, [n for n, _ in hits], fl))
                continue
            for n in fl:
                lines[n - 1] = "[최종 평가 세트 관련 줄 — 내보내기에서 가림]"
                final_lines.append((src, n))
            for n, spans in hits:
                if n in fl:
                    continue
                l = lines[n - 1]
                merged: list[list] = []  # 12-13: 겹치는 구간을 합친 뒤 바꾼다(겹친 채 바꾸면 'kca_0407]a_0407]'처럼 깨졌다)
                for s, e, qid in sorted(spans):
                    if merged and s <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], e)
                    else:
                        merged.append([s, e, qid])
                # 가림 표시 안쪽을 건드리는 구간은 표시 전체로 넓힌다
                for mm in MASK_RE.finditer(l):
                    for sp in merged:
                        if sp[0] < mm.end() and sp[1] > mm.start():
                            sp[0], sp[1] = min(sp[0], mm.start()), max(sp[1], mm.end())
                for sp in merged:  # 낱말·ID 중간에서 끊기지 않게 넓힌다
                    while sp[0] > 0 and re.match(r"[\w\-]", l[sp[0] - 1]):
                        sp[0] -= 1
                    while sp[1] < len(l) and re.match(r"[\w\-]", l[sp[1]]):
                        sp[1] += 1
                    if sp[1] < len(l) and l[sp[1]] == "]" and l[sp[0]:sp[1]].count("[") > l[sp[0]:sp[1]].count("]"):
                        sp[1] += 1
                for s, e, qid in sorted(merged, reverse=True):
                    l = l[:s] + f"[평가 자료 가림: {qid}]" + l[e:]
                    masked.append((src, n, qid, e - s))
                lines[n - 1] = l
            if p.suffix == ".md":  # 두 번째 차례: 가림 표시에 든 id 옆에 남은 칸·인용 조각까지
                ctx = ""
                for n, l in enumerate(lines):
                    ctx = heading_ctx(l, src, ctx)
                    nl, k = point_mask(l, src, ctx)
                    if k:
                        lines[n] = nl
                        point_masked.append((src, n + 1, k))
            (out / dst).parent.mkdir(parents=True, exist_ok=True)
            (out / dst).write_text("\n".join(lines), encoding="utf-8", newline="\n")
        else:
            (out / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out / dst)
        copied.append(dst)
    # 평가 문항 목록(id·출처·정답 unit_id만)
    (out / "data" / "eval").mkdir(parents=True, exist_ok=True)
    for name, f in EVAL_SETS.items():
        with (out / "data" / "eval" / f"question_ids_{name}.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "사례 URL", "정답 근거 unit_id"] if name == "cases" else ["id", "출처", "분쟁 유형", "정답 근거 unit_id"])
            for line in (ROOT / "data" / "v2" / f).open(encoding="utf-8"):
                if line.strip():
                    q = json.loads(line)
                    if name == "cases":  # 소비자원 품목별 피해구제사례 — 상세 화면은 POST라 목록 주소 + 게시물 번호(seq)로 적는다
                        w.writerow([q["id"], q.get("url", ""), " ".join(q["contexts"])])
                    else:
                        w.writerow([q["id"], "한국소비자원 누리집 품목별 FAQ(문항별 URL은 저장하지 않았다)", q.get("dispute_type", ""), " ".join(q["contexts"])])
        copied.append(f"data/eval/question_ids_{name}.csv")
    # 로컬 Neo4j 인증 값은 사본에서만 가린다(원본 저장소의 값은 그대로)
    dc = out / "docker-compose.yml"
    dc.write_text(re.sub(r"(NEO4J_" + r"AUTH:\s*)\S+", lambda m: m.group(1) + "neo4j/${NEO4J_PASSWORD}", dc.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    ee = out / ".env.example"
    ee.write_text(re.sub(r"(?m)^(NEO4J_" + r"PASSWORD=).*$", lambda m: m.group(1) + "change-me", ee.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    # 원본 compose의 로컬 인증 값과 같은 문자열이 코드의 기본값 등에 있으면 사본에서 change-me로 바꾼다
    local_vals = set(re.findall(r"neo4j/(?:[$][{]NEO4J_" + r"PASSWORD:-)?([^}/$\s]{6,})", (ROOT / "docker-compose.yml").read_text(encoding="utf-8")))
    replaced_local = []
    for q in sorted(out.rglob("*")):
        if q.is_file() and ".git" not in q.parts and q.suffix in (".py", ".md", ".yml", ".yaml", ".txt", ".example", ".csv"):
            t = q.read_text(encoding="utf-8", errors="ignore")
            if any(v in t for v in local_vals):
                for v in local_vals:
                    t = t.replace(v, "change-me")
                q.write_text(t, encoding="utf-8", newline="\n")
                replaced_local.append(q.relative_to(out).as_posix())
    # 사본을 다시 검사: 평가 문장·최종 세트 id가 남았는가(검토한 예외 파일은 빼고 센다)
    remain = []
    for q in sorted(out.rglob("*")):
        rel = q.relative_to(out).as_posix()
        if not q.is_file() or ".git" in q.parts or q.suffix not in (".py", ".md", ".csv", ".jsonl", ".yaml", ".yml", ".txt", ".example") or rel in KEEP_DESPITE_HIT:
            continue
        ctx = ""
        for n, l in enumerate(q.read_text(encoding="utf-8", errors="ignore").split("\n"), 1):
            ctx = heading_ctx(l, rel, ctx) if q.suffix == ".md" else ""
            if find_spans(l, idx) or (fin_re and fin_re.search(l)):
                remain.append((rel, n))
            elif q.suffix == ".md" and point_mask(l, rel, ctx)[1]:  # 12-13: 요점 id 옆 칸·인용이 남았는가
                remain.append((rel, n))
            elif q.suffix in (".md", ".csv") and "가림: " in l and re.search(r"\][a-z_]*\d{3,4}\]|가림: [^\]]*\[", l):  # 깨진 가림 표시
                remain.append((rel, n))
    (out / ".gitignore").write_text(GITIGNORE, encoding="utf-8", newline="\n")
    copied.append(".gitignore")

    # 비밀값 검사(값은 출력하지 않는다)
    envs = env_values()
    found = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or ".git" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = p.relative_to(out).as_posix()
        for n, line in enumerate(text.split("\n"), 1):
            for name, v in envs.items():
                if v in line:
                    found.append((rel, n, f"이 PC의 환경변수 {name} 값과 같은 문자열"))
            for kind, pat in SECRET_PATTERNS:
                if re.search(pat, line):
                    found.append((rel, n, kind))
    if a.init:
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=out, check=True)

    by_dir = Counter((c.split("/")[0] if "/" in c else "(최상위)") for c in copied)
    size = sum((out / c).stat().st_size for c in copied)
    excl = Counter()
    cs = {s for s, _ in files}
    for t in tracked:
        if t not in cs:
            excl[(t.split("/")[0] + ("/" + t.split("/")[1] if t.startswith(("data/v2", "results/")) else "")) if "/" in t else "(최상위) " + t] += 1
    rep = ["# 공유용 내보내기 보고 (scripts/export_public.py)", "",
           f"내보낸 폴더: `{out}` — 파일 {len(copied)}개, {size / 1e6:.1f}MB. git 기록 없음" + (", `git init`만 함(커밋·원격·push 없음)." if a.init else "."),
           "", "## 내보낸 파일 — 폴더별", "", "| 폴더 | 파일 수 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(by_dir.items())]
    rep += ["", "## 내보내지 않은 것(git에 있는 파일 기준, 폴더별 개수)", "", "| 폴더·파일 | 수 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(excl.items())]
    rep += ["", "git에 없는 것(.env, raw/, results/의 답변·판정본, call_log, 임베딩 캐시)은 허용 목록에 없으므로 내보내지 않는다.",
            "", f"## 평가 자료가 인용된 곳 — 문서(내보내기 사본에서 가림, 원본은 그대로): {len(masked)}곳", "", "| 파일 | 줄 수 | 가린 구간 수 | 걸린 문항·요점(앞 8개) |", "|---|---|---|---|"]
    g = defaultdict(list)
    for src, n, qid, _ in masked:
        g[src].append((n, qid))
    for src, L in sorted(g.items()):
        rep.append(f"| {src} | {len({n for n, _ in L})} | {len(L)} | {', '.join(list(dict.fromkeys(q for _, q in L))[:8])} |")
    rep += ["", "줄 번호(파일: 줄…):", ""] + [f"- {src}: {', '.join(map(str, sorted({n for n, _ in L})))}" for src, L in sorted(g.items())]
    pg = defaultdict(list)
    for src, n, k in point_masked:
        pg[src].append((n, k))
    rep += ["", f"## 요점 id·문항 id 옆 칸·인용 가림(12-13, 길이 무관): {sum(k for _, _, k in point_masked)}곳 · {len(point_masked)}줄", "",
            "| 파일 | 줄 수 | 가린 칸·인용 수 |", "|---|---|---|"] + [f"| {s} | {len(L)} | {sum(k for _, k in L)} |" for s, L in sorted(pg.items())]
    rep += ["", f"## 최종 평가 세트 문항 id가 나오는 줄(줄 전체 가림): {len(final_lines)}줄", ""]
    fg = defaultdict(list)
    for src, n in final_lines:
        fg[src].append(n)
    rep += [f"- {src}: {', '.join(map(str, L))}" for src, L in sorted(fg.items())] or ["- 없음"]
    rep += ["", f"## 평가 자료·최종 세트 id가 걸려 내보내지 않은 코드·자료 파일: {len(dropped)}개", ""]
    rep += [f"- {src}: 평가 문장 줄 {h[:12]}{'…' if len(h) > 12 else ''} / 최종 세트 id 줄 {f[:12]}{'…' if len(f) > 12 else ''}" for src, h, f in dropped] or ["- 없음"]
    rep += ["", f"## 가림 검사에 걸렸지만 내보낸 파일(검토한 예외): {len(kept)}개", ""] + ([f"- {src}: 줄 {h} — {KEEP_DESPITE_HIT[src]}" for src, h in kept] or ["- 없음"])
    rep += ["", f"## 사본 재검사 — 평가 문장·최종 세트 id가 남은 줄: {len(remain)}건(위 예외 파일 제외)", ""] + ([f"- {f}:{n}" for f, n in remain] or ["- 없음"])
    rep += ["", "사본에서 바꾼 것: docker-compose.yml의 NEO4J_AUTH는 `neo4j/${NEO4J_PASSWORD}` 참조로, .env.example의 NEO4J_PASSWORD는 `change-me`로(원본 저장소의 값은 그대로). 같은 값이 기본값으로 적힌 파일도 `change-me`로: " + (", ".join(replaced_local) or "없음") + "."]
    rep += ["", f"## 비밀값 검사 — {len(found)}건(파일·줄 번호·종류만, 값은 적지 않는다)", ""]
    rep += [f"- {f}:{n} — {k}" for f, n, k in found] or ["- 걸린 것 없음"]
    rep += ["", f"검사한 것: 키 형태 패턴 {len(SECRET_PATTERNS)}종, 이 PC 환경변수·.env 값과의 글자 일치({len(envs)}개 값: {', '.join(sorted(envs))}), 이메일 주소."]
    (ROOT / a.report).write_text("\n".join(rep) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(rep[:2] + rep[2:3]))
    print(f"사본 재검사 남은 줄 {len(remain)}")
    print(f"요점·문항 id 옆 가림 {sum(k for _, _, k in point_masked)}곳({len(point_masked)}줄) · 가린 구간 {len(masked)} · 최종 세트 줄 {len(final_lines)} · 뺀 파일 {len(dropped)} · 비밀값 검사 {len(found)}건 → {a.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
