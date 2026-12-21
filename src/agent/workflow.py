"""
Test-generation agent.

A minimal tool-calling loop (no LangGraph). The LLM is given two tools
(search_code, get_definition) and asked to generate pytest tests for a target
function. It decides which tools to call to gather the function's real source
and its dependencies, then writes the tests grounded in that actual code.

This is the "agent" capability: the model plans and acts via tools, rather than
answering in a single shot.
"""
import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from src.agent.tools import TOOL_SCHEMAS

load_dotenv()

SYSTEM_PROMPT = """You are a senior Python engineer that writes pytest unit tests.

You have tools to explore a real codebase:
- search_code(query): find relevant code
- get_definition(name): fetch the full source of a function/class

Workflow:
1. Use get_definition (and search_code if needed) to read the ACTUAL source of
   the target function and anything it depends on. Never guess at the code.
2. Then write focused pytest tests covering the main behavior and edge cases.
3. Import from the module path that matches the file you read, e.g. code in
   `app/core/security.py` -> `from app.core.security import create_access_token`.
   Make the tests runnable as-is: no network, no placeholders.
4. Before answering, check every name you use is imported or defined
   (e.g. if you call base64.urlsafe_b64decode, you must `import base64`).
   Define helper functions above the tests that use them.

Return ONLY the final pytest code in a single Python code block. Base the tests
strictly on the real code you retrieved.
"""

MAX_TOOL_ROUNDS = 5


def strip_code_fences(text):
    """Return just the code from a ```python ... ``` reply (or the text as-is)."""
    if not text:
        return ""
    text = text.strip()
    if "```" in text:
        start = text.find("```")
        end = text.rfind("```")
        if end > start:
            body = text[start + 3:end]
            if body.startswith("python"):
                body = body[len("python"):]
            return body.strip()
    return text


class TestAgent:
    # pytest would try to collect a class named Test* -- tell it not to.
    __test__ = False

    def __init__(self, tools, model="gpt-4.1-mini", client=None):
        self.tools = tools  # a CodeTools instance
        self.client = client or OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.trace = []  # (tool_name, args) of every call, for display/debugging

    def generate_tests(self, target):
        """target: a function/class name, e.g. 'create_access_token'."""
        self.trace = []
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Generate pytest tests for `{target}`."},
        ]

        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                temperature=0,
            )
            msg = response.choices[0].message

            # No tool calls -> the model produced its final answer (the tests).
            if not msg.tool_calls:
                return msg.content or ""

            # Otherwise, run each requested tool and feed results back.
            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments}}
                    for c in msg.tool_calls
                ],
            })
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                self.trace.append((call.function.name, args))
                result = self.tools.dispatch(call.function.name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result)[:6000],  # keep tool payload bounded
                })

        # Tool budget used up: ask for the tests with tools switched off, using
        # everything gathered so far, instead of returning nothing.
        messages.append({"role": "user",
                         "content": "Stop calling tools. Write the pytest tests now "
                                    "from the code you have already retrieved."})
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=TOOL_SCHEMAS,
            tool_choice="none", temperature=0,
        )
        return response.choices[0].message.content or ""
