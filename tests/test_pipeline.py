"""
Offline tests: no model downloads, no API key.

A tiny bag-of-words "embedder", a pass-through reranker and a scripted fake
OpenAI client stand in for the real models, so the ingestion -> retrieval ->
agent pipeline is checked end to end on demo/sample_app.

    pip install pytest
    python -m pytest tests -q
"""
import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.agent.tools import CodeTools
from src.agent.workflow import TestAgent, strip_code_fences
from src.ingestion.chunker import chunk_repo
from src.ingestion.scanner import scan_python_files
from src.rag.bm25_search import BM25Retriever
from src.rag.hybrid_search import HybridRetriever
from src.rag.vector_store import VectorStore

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "demo", "sample_app")


class FakeEmbedder:
    """Hashed bag-of-words vectors, L2-normalised -- enough to rank by overlap."""
    DIM = 256

    def create_embeddings(self, texts):
        out = np.zeros((len(texts), self.DIM), dtype="float32")
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, hash(tok) % self.DIM] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class PassThroughReranker:
    def rerank(self, query, results):
        return results


@pytest.fixture(scope="module")
def index():
    chunks = chunk_repo(scan_python_files(SAMPLE))
    emb = FakeEmbedder()
    vs = VectorStore()
    vs.build(emb.create_embeddings([c["chunk_text"] for c in chunks]), chunks)
    hybrid = HybridRetriever(vs, BM25Retriever(chunks))
    return chunks, emb, hybrid


def test_parser_finds_functions_methods_and_lines(index):
    chunks, _, _ = index
    names = {c["name"]: c for c in chunks}
    assert "create_access_token" in names
    assert "Cart.total" in names and names["Cart.total"]["type"] == "method"
    tok = names["create_access_token"]
    src = open(os.path.join(SAMPLE, tok["file"]), encoding="utf-8").read().splitlines()
    assert src[tok["start_line"] - 1].startswith("def create_access_token")


def test_vector_store_never_returns_padding():
    vs = VectorStore()
    docs = [{"id": "a"}, {"id": "b"}]
    vs.build(np.eye(2, dtype="float32"), docs)
    res = vs.search(np.array([1, 0], dtype="float32"), k=10)  # k > n
    assert [r["document"]["id"] for r in res] == ["a", "b"]


def test_hybrid_merges_duplicates_and_ranks_right_file(index):
    _, emb, hybrid = index
    q = "where do we create an access token"
    res = hybrid.search(q, emb.create_embeddings([q])[0], k=5)
    ids = [r["document"]["id"] for r in res]
    assert len(ids) == len(set(ids)), "same chunk returned twice"
    assert all(0 <= r["score"] <= 1.0 + 1e-6 for r in res)
    # crude fake embedder + no reranker: the right definition is in the top 3
    assert "create_access_token" in [r["document"]["name"] for r in res[:3]]


def test_get_definition_prefers_real_definition(index):
    chunks, emb, hybrid = index
    tools = CodeTools(chunks, emb, hybrid, PassThroughReranker())
    assert tools.get_definition("total")["name"] == "Cart.total"
    assert "error" in tools.dispatch("get_definition", {"wrong": "arg"})
    assert "error" in tools.dispatch("nope", {})


def _msg(content=None, calls=None):
    tool_calls = None
    if calls:
        tool_calls = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(
            name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(calls)]
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class FakeClient:
    """Replays scripted replies and records what the agent sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.sent.append(kwargs)
        return self.replies.pop(0)


def test_agent_tool_loop_reads_real_source(index):
    chunks, emb, hybrid = index
    client = FakeClient([
        _msg(calls=[("get_definition", {"name": "create_access_token"})]),
        _msg(content="```python\ndef test_x():\n    assert True\n```"),
    ])
    agent = TestAgent(CodeTools(chunks, emb, hybrid, PassThroughReranker()), client=client)
    out = agent.generate_tests("create_access_token")
    assert strip_code_fences(out) == "def test_x():\n    assert True"
    assert agent.trace == [("get_definition", {"name": "create_access_token"})]
    tool_msg = client.sent[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "hmac.new" in tool_msg["content"]


def test_agent_finishes_when_tool_budget_runs_out(index):
    chunks, emb, hybrid = index
    loop = [_msg(calls=[("search_code", {"query": "token"})])] * 5
    client = FakeClient(loop + [_msg(content="def test_y(): pass")])
    agent = TestAgent(CodeTools(chunks, emb, hybrid, PassThroughReranker()), client=client)
    assert agent.generate_tests("x") == "def test_y(): pass"
    assert client.sent[-1]["tool_choice"] == "none"
