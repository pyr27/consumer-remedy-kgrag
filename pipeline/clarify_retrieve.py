"""되묻기 경로의 검색과 모델 호출 (12-03 뼈대). v1 경로(kg/retrieve.retrieve)는 건드리지 않는다.

검색 기준(12-03 저자 결정): v2 복원 그래프의 fill61. 업종 기준 자리(최대 8)는 사용자가 업종 질문에서 업종을 고른 경우에만 쓰고,
fill61의 61자리 밖에 더한다(묶음 최대 69). 고르지 않으면 fill61 그대로. 자동 품목 판별에 의한 병행 검색은 채택하지 않았다.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kg"))

from . import clarify as C  # noqa: E402

FILL = 61
# 업종 후보 프롬프트(초안 — 저자 확인 전에는 평가에 쓰지 않는다). 1단계(업종 묶음)는 kg/retrieve.GROUP_PROMPT 그대로.
ITEM_CAND_VERSION = "c2"
ITEM_CAND_PROMPT = """소비자 상담 질문의 물품·서비스가 소비자분쟁해결기준의 어느 품목에 해당할 수 있는지 후보를 고르세요.
각 품목 뒤의 예시는 고시가 든 해당 품목과 일상 표현입니다. 사용자에게 "어떤 서비스(물건)인가요?"라고 되물을 때 보여 줄 선택지로 씁니다.

[품목]
{options}

해당할 가능성이 높은 순서로 최대 4개 고르세요. 가능성이 없는 품목은 넣지 마세요. 해당할 만한 것이 없으면 [].
질문만으로 한 품목이 분명하면 그 하나만 고르세요.
JSON으로만 답하세요: {{"items": ["item-..", ...]}}

[질문]
{question}"""


def item_candidates(driver, question: str, n: int = C.ITEM_CANDIDATES) -> list[dict]:
    """업종 질문의 선택지 후보 [{id, name}] (최대 n). 1단계 = route_items와 같은 업종 묶음 호출(캐시 공유), 2단계 = 후보 프롬프트."""
    import re

    import retrieve as R
    items = R.item_categories(driver)
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(it["grp"], []).append(it)
    gids = {f"G{k:02d}": g for k, g in enumerate(groups, 1)}
    clean = {g: re.sub(r"^\d+\.\s*|\(\d+개 (?:업종|품목|품종)\)", "", g).strip() for g in groups}
    sector = {it["grp"]: "[상품]" if int(it["id"].split("-")[1]) <= 5 else "[서비스업]" for it in items}
    options = "\n".join(f"- {k}: {sector[g]} {clean[g]} — {', '.join(i['name'] for i in groups[g])}" for k, g in gids.items())
    prompt = R.GROUP_PROMPT.format(options=options, question=question)
    got = R._ask_json(prompt, hashlib.sha1(f"group-{R.ITEM_VERSION}|{R.CHAT_MODEL}|{prompt}".encode()).hexdigest())
    chosen = [gids[g] for g in (str(x).split(":")[0].strip() for x in got.get("groups", [])) if g in gids][:2]
    if not chosen:
        return []
    cand = [i for g in chosen for i in groups[g]]
    options = "\n".join(f"- {i['id']}: {i['name']} — {i['aliases'] or '(예시 없음)'}" for i in cand)
    prompt = ITEM_CAND_PROMPT.format(options=options, question=question)
    got = R._ask_json(prompt, hashlib.sha1(f"itemcand-{ITEM_CAND_VERSION}|{R.CHAT_MODEL}|{prompt}".encode()).hexdigest())
    by = {i["id"]: i for i in cand}
    out = []
    for x in got.get("items", []):
        if x in by and x not in [o["id"] for o in out]:
            out.append({"id": x, "name": re.sub(r"\s*\(\d+개 (?:업종|품목|품종)\)", "", re.sub(r"^[①-⑳\(\)\d\.\s]+", "", by[x]["name"])).strip() or by[x]["name"]})
    return out[:n]


def item_rows(driver, question: str, rewrite: dict, picked_item: str, k: int = C.ITEM_SLOTS) -> list[tuple[str, float]]:
    """고른 업종의 기준 행(복원 stdr + 그 품목 std 행)을 질의와의 hybrid 순위로. 품목 안 순위가 필요하므로 후보 풀은 말뭉치 전체."""
    import retrieve as R
    kw = (rewrite or {}).get("keywords")
    ft_query = " ".join(kw) if kw else question
    vec = R.embed_query(f"{question}\n쟁점: {(rewrite or {}).get('issue', '')}\n용어: {', '.join(kw)}") if kw else R.embed_query(question)
    n_units = driver.execute_query("MATCH (u:Unit) RETURN count(u) AS n")[0][0]["n"]
    recs, _, _ = driver.execute_query("MATCH (c:Category {category_id: $i})-[:APPLIES_TO]->(u:Unit) RETURN u.unit_id AS id", {"i": picked_item})
    return R.entry(driver, ft_query, {r["id"] for r in recs}, k=k, pool=n_units, vec=vec)


TYPE_CAP = 2  # 업종 자리: 같은 상위 분쟁유형에서 최대 2행(12-03 저자 결정 6)


def top_type(unit_id: str, text: str) -> str:
    """복원 단위 글 '[표 제목] 상위 > 하위 → 기준'의 상위 분쟁유형. 비고·글 단위와 형식이 다른 단위(std 행 등)는 단위마다 따로 센다."""
    import re
    t = re.sub(r"^\[[^\]]*\]\s*", "", text or "")
    if t.startswith("비고") or " → " not in t:
        return f"단위:{unit_id}"
    return t.split(" → ")[0].split(" > ")[0].strip()


def cap_by_type(driver, ranked: list[tuple[str, float]], k: int = C.ITEM_SLOTS, cap: int = TYPE_CAP) -> list[tuple[str, float]]:
    recs, _, _ = driver.execute_query("MATCH (u:Unit) WHERE u.unit_id IN $ids RETURN u.unit_id AS id, u.text AS text", {"ids": [u for u, _ in ranked]})
    text = {r["id"]: r["text"] for r in recs}
    out, n = [], {}
    for u, sc in ranked:
        t = top_type(u, text.get(u, ""))
        if n.get(t, 0) >= cap:
            continue
        n[t] = n.get(t, 0) + 1
        out.append((u, sc))
        if len(out) == k:
            break
    return out


def retrieve_clarified(driver, question: str, cats: list[str], rewrite: dict, items: list[str] | None = None, picked_item: str = ""):
    """picked_item이 없으면 retrieve(fill=61) 그대로(묶음 61).
    있으면(12-03 저자 결정 A3): fill61을 그대로 만든 뒤 **61자리 밖에** 고른 업종의 기준 행을 최대 8개 더한다(묶음 최대 69).
    fill61의 단위는 하나도 밀려나지 않는다. 품목 기준으로 라우팅된 질문이면 품목 범위도 고른 업종 하나로 바꾼다."""
    import retrieve as R
    if not picked_item:
        return R.retrieve(driver, question, cats, rewrite=rewrite, by_article=True, items=items, fill=FILL)
    pack = R.retrieve(driver, question, cats, rewrite=rewrite, by_article=True,
                      items=[picked_item] if "dispute_standard" in (cats or []) else items, fill=FILL)
    have = set(pack.unit_ids)
    ranked = [(u, sc) for u, sc in item_rows(driver, question, rewrite, picked_item, k=400) if u not in have]
    extra = [R.Item(u, "진입", f"업종 기준 자리(사용자가 고른 업종 {picked_item}) {sc:.4f}") for u, sc in cap_by_type(driver, ranked)]
    R.fill_text(driver, extra)
    pack.items.extend(extra)
    return pack


SELECT_CACHE = ROOT / "results" / "kg" / "clarify_select_cache.jsonl"
_CACHES: dict = {}


def _load_cache(path: Path) -> dict:
    import json
    if path not in _CACHES:
        _CACHES[path] = {}
        if path.exists():
            for line in path.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    _CACHES[path][r["key"]] = r["value"]
    return _CACHES[path]


def _append_cache(path: Path, key: str, value) -> None:
    import json
    _load_cache(path)[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def select_fn(catalog: list[dict], model: str | None = None):
    """고르기 호출: (질문, 거래 유형) → 모델 JSON. 기본 모델은 라우터와 같은 작은 모델(OPENAI_MODEL). 호출은 calllog의 'clarify_select' 단계로 남는다."""
    import retrieve as R

    from rag import calllog

    import hashlib
    import json

    def f(question: str, cats: list[str], items: list[str] | None = None) -> dict:
        # 고르기 결과는 라우팅처럼 캐시해 고정한다(12-03 저자 결정): 키 = 모델 + 프롬프트 전문. 같은 질문·카탈로그·프롬프트면 다시 부르지 않는다
        prompt = C.select_prompt(catalog, question, cats, items)
        key = hashlib.sha1(f"select-{C.SELECT_VERSION}|{model or R.CHAT_MODEL}|{prompt}".encode()).hexdigest()
        cache = _load_cache(SELECT_CACHE)
        if key in cache:
            return cache[key]
        got = call(question, cats, items)
        _append_cache(SELECT_CACHE, key, got)
        return got

    def call(question: str, cats: list[str], items: list[str] | None = None) -> dict:
        with calllog.stage("clarify_select"):
            if model and model.startswith("claude"):
                import anthropic
                # Haiku 5.5는 추론이 기본 켜짐 → 빠른 고르기 단계라 끈다(effort high 이하에서 허용). temperature는 보내지 않는다(기본값 아닌 값은 400)
                r = anthropic.Anthropic().messages.create(model=model, max_tokens=1500, thinking={"type": "disabled"},
                                                          messages=[{"role": "user", "content": C.select_prompt(catalog, question, cats, items)}])
                text = "".join(b.text for b in r.content if b.type == "text")
                return json.loads(text[text.find("{"):text.rfind("}") + 1] or "{}")
            return R._chat_json(C.select_prompt(catalog, question, cats, items))
    return f
