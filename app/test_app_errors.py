"""화면 오류 경로: 파이프라인이 예외를 내면 사용자에게 일반 안내 + 1372를 보여 준다 (Neo4j·API 없이)."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.app as A  # noqa: E402


class FakeMsg:
    def __init__(self, content=""):
        self.content, self.elements, self.updated = content, [], 0

    async def send(self):
        return self

    async def update(self):
        self.updated += 1


def _run(exc):
    sent = []

    def make_msg(content=""):
        m = FakeMsg(content)
        sent.append(m)
        return m

    def boom(question, msg):
        raise exc

    orig = (A.cl.Message, A.cl.make_async, A.run_pipeline)
    A.cl.Message = make_msg
    A.cl.make_async = lambda f: (lambda *a, **k: asyncio.sleep(0, result=f(*a, **k)))
    A.run_pipeline = boom
    try:
        fn = getattr(A.on_message, "__wrapped__", A.on_message)
        asyncio.run(fn(FakeMsg("질문")))
    finally:
        A.cl.Message, A.cl.make_async, A.run_pipeline = orig
    return sent[0]


def test_error_message_generic():
    m = _run(RuntimeError("x"))
    assert "문제가 생겼습니다" in m.content and "1372" in m.content and m.updated == 1


def test_error_message_neo4j():
    class ServiceUnavailable(Exception):
        pass
    m = _run(ServiceUnavailable("down"))
    assert "검색 데이터베이스 연결" in m.content
