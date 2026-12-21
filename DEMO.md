# Demo guide

A 90-second screen recording that shows the two things this project does:
answers about a codebase with exact file:line citations, and a tool-calling
agent that writes pytest tests which then actually pass.

## 1. Set up (once)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
echo OPENAI_API_KEY=sk-your-key > .env
```

Warm the model cache once so the recording doesn't show downloads:

```bash
python demo.py --no-run
```

## 2. Option A: terminal demo (easiest to record)

```bash
python demo.py
```

It runs against `demo/sample_app`, a small auth + shopping cart app with
password hashing, signed tokens and discount codes, and shows four steps:

1. **Indexing**: files are split into functions, classes and methods by the
   tree-sitter parser, with exact line numbers.
2. **Q&A**: three questions, each answered with `file:line` citations and the
   source chunks used.
3. **Agent**: the tool calls it makes (`get_definition(...)`,
   `search_code(...)`), then the pytest file it writes, saved to
   `demo/output/`.
4. **Proof**: pytest runs the generated tests against the real code.

Variations:

```bash
python demo.py --target Cart.total
python demo.py --question "how are passwords verified?" --target verify_password
python demo.py --repo path/to/your/repo --target some_function
```

## 3. Option B: web app demo (looks best)

```bash
streamlit run app.py
```

1. Upload `demo/sample_app.zip`.
2. **Ask the codebase** tab: type `where are access tokens created?` and open
   a source to show the exact lines.
3. Ask `how is a token's expiry checked?`
4. **Generate tests** tab: enter `create_access_token` and click
   **Generate tests**. The "Agent steps" line shows the tools it called.

## Recording script (about 90 seconds)

| Time | Show | Say |
|---|---|---|
| 0:00 | App open, ZIP uploaded | "This agent understands a Python codebase. I've uploaded a small auth and shopping-cart app." |
| 0:10 | "Indexed N definitions" | "It parses the code with tree-sitter into real functions and classes, with exact line numbers, so citations can't be made up." |
| 0:20 | Ask "where are access tokens created?" | "Hybrid search (semantic plus keyword) with a reranker finds the code, and the answer cites the exact file and lines." |
| 0:40 | Expand a source | "Here's the actual code it used." |
| 0:50 | Generate tests for `create_access_token` | "Now the agent. It decides which tools to call, reads the real function and what it depends on, then writes tests." |
| 1:10 | Terminal: `python demo.py` step 4, tests passing | "And the tests it wrote pass against the real code." |
| 1:25 | README evaluation table | "On a 74-file FastAPI backend it gets 90% file-level retrieval accuracy." |

Tips: record at 1080p, zoom the browser to 125%, and keep each question
typed in advance in a text file to paste.

## Offline tests

The core pipeline is covered by tests that need no API key or model
downloads:

```bash
python -m pytest tests -q
```
