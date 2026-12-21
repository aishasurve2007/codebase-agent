"""
One-command demo of the Codebase Intelligence Agent.

Indexes a Python repo, asks it a few questions (answers cite file:line),
then has the tool-calling agent write pytest tests for a function and
runs those tests for real.

Usage (from the project root, venv active, OPENAI_API_KEY in .env):
    python demo.py                                  # uses demo/sample_app
    python demo.py --repo path/to/repo --target my_function
    python demo.py --question "where is the cart total calculated?"

The generated tests are saved to demo/output/test_<target>.py.
"""
import argparse
import os
import subprocess
import sys
import time

from src.agent.tools import CodeTools
from src.agent.workflow import TestAgent, strip_code_fences
from src.ingestion.chunker import chunk_repo
from src.ingestion.scanner import scan_python_files
from src.rag.answerer import Answerer
from src.rag.bm25_search import BM25Retriever
from src.rag.embedder import Embedder
from src.rag.hybrid_search import HybridRetriever
from src.rag.reranker import Reranker
from src.rag.vector_store import VectorStore

DEFAULT_REPO = os.path.join("demo", "sample_app")
DEFAULT_QUESTIONS = [
    "Where are access tokens created?",
    "How is a token's expiry checked?",
    "How are discount codes applied to the cart total?",
]
DEFAULT_TARGET = "create_access_token"


def banner(text):
    print("\n" + "=" * 72)
    print(f"  {text}")
    print("=" * 72)


def build(repo_dir):
    banner(f"1. Indexing {repo_dir}")
    t0 = time.time()
    files = scan_python_files(repo_dir)
    chunks = chunk_repo(files)
    embedder, reranker = Embedder(), Reranker()
    vs = VectorStore()
    vs.build(embedder.create_embeddings([c["chunk_text"] for c in chunks]), chunks)
    hybrid = HybridRetriever(vs, BM25Retriever(chunks))
    kinds = {}
    for c in chunks:
        kinds[c["type"]] = kinds.get(c["type"], 0) + 1
    print(f"   {len(files)} files -> {len(chunks)} definitions {kinds}  ({time.time() - t0:.1f}s)")
    return chunks, embedder, reranker, hybrid


def ask(question, embedder, reranker, hybrid, answerer):
    print(f"\nQ: {question}")
    t0 = time.time()
    results = hybrid.search(question, embedder.create_embeddings([question])[0], k=10)
    results = reranker.rerank(question, results)[:5]
    result = answerer.answer(question, results)
    print(f"A: {result['answer']}")
    print("   sources: " + ", ".join(
        f"{s['file']}:{s['start_line']}-{s['end_line']}" for s in result["sources"][:3]))
    print(f"   ({time.time() - t0:.1f}s)")


def generate_tests(target, repo_dir, chunks, embedder, reranker, hybrid):
    banner(f"3. Agent writing pytest tests for `{target}`")
    agent = TestAgent(CodeTools(chunks, embedder, hybrid, reranker))
    t0 = time.time()
    code = strip_code_fences(agent.generate_tests(target))
    for name, args in agent.trace:
        print(f"   tool call -> {name}({', '.join(repr(v) for v in args.values())})")
    print(f"   done in {time.time() - t0:.1f}s\n")
    print(code)

    os.makedirs(os.path.join("demo", "output"), exist_ok=True)
    out = os.path.join("demo", "output", f"test_{target.replace('.', '_')}.py")
    with open(out, "w", encoding="utf-8") as f:
        f.write(code + "\n")
    print(f"\n   saved to {out}")
    return out


def run_tests(test_file, repo_dir):
    banner("4. Running the generated tests")
    # Run from inside the target repo so its packages import first (the project
    # root has its own app.py, which would shadow a target package named `app`).
    repo_dir = os.path.abspath(repo_dir)
    env = dict(os.environ, PYTHONPATH=repo_dir)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "--rootdir", repo_dir, os.path.abspath(test_file)],
        cwd=repo_dir, env=env)
    return proc.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Python repo directory to index")
    ap.add_argument("--question", action="append", help="question to ask (repeatable)")
    ap.add_argument("--target", default=DEFAULT_TARGET, help="function/class to write tests for")
    ap.add_argument("--no-run", action="store_true", help="don't run the generated tests")
    args = ap.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Put it in .env or export it, then re-run.")

    chunks, embedder, reranker, hybrid = build(args.repo)

    banner("2. Asking the codebase (answers cite file:line)")
    answerer = Answerer()
    for q in args.question or DEFAULT_QUESTIONS:
        ask(q, embedder, reranker, hybrid, answerer)

    test_file = generate_tests(args.target, args.repo, chunks, embedder, reranker, hybrid)
    if not args.no_run:
        sys.exit(run_tests(test_file, args.repo))


if __name__ == "__main__":
    main()
