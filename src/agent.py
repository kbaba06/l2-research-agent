"""10-K research agent: LangGraph graph over MCP tools (own filings server + Tavily web search).

Graph:  START -> agent -(tool calls)-> tools -> guard -> agent ...
                  agent -(draft)-> reflect -(ok)-> finalize -> END
                                   reflect -(revise)-> agent
                  guard -(limit hit)-> finalize
CLI:    python -m src.agent "question"     (one question)
        python -m src.agent                (chat REPL, one memory thread)
"""

import asyncio
import json
import logging
import operator
import os
import re
import sys
import time
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.config import settings
from src.log import cost_usd, log_step

ROOT = Path(__file__).resolve().parent.parent
logging.getLogger("httpx").setLevel(logging.WARNING)
WEB_TOOLS = {"tavily_search", "tavily_extract"}
REVIEWER = "reviewer"
TOOL_TIMEOUT = timedelta(seconds=60)  # a hung MCP tool fails instead of blocking forever

SYSTEM_PROMPT = """You are a financial research analyst answering questions about companies'
Form 10-K annual reports. Today is {today}.

Work step by step and use tools:
- search_filings for any fact from a filing; pass `company` to keep results to one company.
  Use list_filings if unsure which companies are available.
- Cite every filing fact exactly as the search result labels it, e.g. [apple-10k.pdf p.42].
- calculate for every arithmetic result (growth rates, ratios, sums); never compute in your head.
- tavily_search / tavily_extract only for information not in the filings (recent news, current
  events). Cite web facts with the full https:// URL, never a search-result ID.
- If a company's filing is not in the knowledge base, say so first. You may then add web
  information, clearly labelled as coming from the web rather than a filing.
- save_report only when the user asks for a report.
If the information is not available, say so plainly instead of guessing."""

REFLECT_PROMPT = """You review a research analyst's draft answer before it reaches the user.
Check: (1) it answers the question asked; (2) every figure taken from a filing carries a citation
like [file.pdf p.N]; web facts must cite a full https:// URL (IDs like [34c491-00] are not
citations) and figures from the web must be labelled as not coming from a filing; (3) numbers
match the tool results; (4) nothing is stated that the tool results do not support.
Minor style issues do not matter.
Reply with JSON only: {"ok": true or false, "critique": "<what to fix, empty if ok>"}"""

FINALIZE_PROMPT = """A safety limit was reached ({reason}). Do not call tools. Answer the user's
question as well as you can from the information already gathered, with citations, and state
clearly what is still missing."""


class State(TypedDict):
    messages: Annotated[list, add_messages]
    thread_id: str
    run_id: str
    steps: int
    tool_calls: int
    tokens: int
    cost_usd: float
    reflections: int
    stop_reason: str | None
    trace: Annotated[list[dict], operator.add]


@dataclass
class RunResult:
    answer: str
    stop_reason: str | None
    steps: int
    tool_calls: int
    tokens: int
    cost_usd: float
    latency_ms: int
    tools_used: list[str]
    trace: list[dict]


# --- pure routing / parsing helpers -------------------------------------------------------


def route_after_agent(state: State) -> Literal["tools", "reflect"]:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "reflect"


def check_limits(state: State) -> str | None:
    if state["tool_calls"] > settings.max_tool_calls:
        return f"max_tool_calls ({settings.max_tool_calls})"
    if state["cost_usd"] > settings.max_cost_usd:
        return f"max_cost_usd ({settings.max_cost_usd})"
    if state["steps"] >= settings.max_steps:
        return f"max_steps ({settings.max_steps})"
    return None


def route_after_guard(state: State) -> Literal["agent", "finalize"]:
    return "finalize" if state["stop_reason"] else "agent"


def route_after_reflect(state: State) -> Literal["agent", "finalize"]:
    last = state["messages"][-1]
    return "agent" if isinstance(last, HumanMessage) and last.name == REVIEWER else "finalize"


def parse_verdict(text: str) -> tuple[bool, str]:
    """(ok, critique) from the reviewer's JSON reply; unparseable means ok (never loop on junk)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    return data.get("ok") is not False, str(data.get("critique") or "")


def limit_note(stop_reason: str) -> str:
    return f"\n\n_Stopped early: limit {stop_reason} reached, so this answer may be incomplete._"


def clean_answer(text: str) -> str:
    """gpt-oss often cites with 【...】; normalize to the [...] format the prompt asks for."""
    return text.replace("【", "[").replace("】", "]")


def _turn(messages: list) -> tuple[int, str]:
    """Index and text of the current user question (reviewer critiques are not questions)."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage) and m.name != REVIEWER:
            return i, m.text
    return 0, ""


async def _ainvoke_retrying(runnable, messages: list, attempts: int = 3) -> AIMessage:
    """gpt-oss on Groq sometimes garbles a tool name (e.g. 'search_filings<|channel|>commentary')
    and Groq rejects it with 400 tool_use_failed; the same request usually works on a retry."""
    for attempt in range(attempts):
        try:
            return await runnable.ainvoke(messages)
        except Exception as e:
            if "tool_use_failed" not in str(e) or attempt == attempts - 1:
                raise


def _usage(msg: AIMessage) -> tuple[int, int]:
    u = msg.usage_metadata or {}
    return u.get("input_tokens", 0), u.get("output_tokens", 0)


# --- graph ----------------------------------------------------------------------------------


def build_graph(model, tools: list[BaseTool]):
    with_tools = model.bind_tools(tools)
    no_tools = model.bind_tools(tools, tool_choice="none")
    tool_node = ToolNode(tools)

    def record(state: State, node: str, **kw) -> dict:
        return log_step({"thread_id": state["thread_id"], "run_id": state["run_id"],
                         "node": node, **kw})

    def llm_update(state: State, node: str, msg: AIMessage, t0: float, **extra) -> dict:
        tin, tout = _usage(msg)
        cost = cost_usd(tin, tout)
        rec = record(state, node, latency_ms=int((time.perf_counter() - t0) * 1000),
                     input_tokens=tin, output_tokens=tout, cost_usd=round(cost, 6), **extra)
        return {"tokens": state["tokens"] + tin + tout, "cost_usd": state["cost_usd"] + cost,
                "trace": [rec]}

    async def agent(state: State) -> dict:
        t0 = time.perf_counter()
        system = SystemMessage(SYSTEM_PROMPT.format(today=date.today().isoformat()))
        msg = await _ainvoke_retrying(with_tools, [system, *state["messages"]])
        upd = llm_update(state, "agent", msg, t0,
                         tool=",".join(c["name"] for c in msg.tool_calls) or None)
        return {**upd, "messages": [msg], "steps": state["steps"] + 1}

    async def tools(state: State) -> dict:
        t0 = time.perf_counter()
        calls = state["messages"][-1].tool_calls
        try:
            out = await tool_node.ainvoke(state)
        except Exception as e:  # transport/session failure: answer every call so the thread
            _drop_agent()       # stays valid, and reconnect MCP on the next question
            out = {"messages": [ToolMessage(f"Error: tool failed: {e}", tool_call_id=c["id"])
                                for c in calls]}
        ms = int((time.perf_counter() - t0) * 1000)
        recs = [record(state, "tools", tool=c["name"], args=c["args"], latency_ms=ms)
                for c in calls]
        return {**out, "tool_calls": state["tool_calls"] + len(calls), "trace": recs}

    async def guard(state: State) -> dict:
        reason = check_limits(state)
        return {"stop_reason": reason,
                "trace": [record(state, "guard", stop_reason=reason)] if reason else []}

    async def reflect(state: State) -> dict:
        if state["reflections"] >= settings.max_reflections:
            return {"trace": [record(state, "reflect", verdict="skipped (max reflections)")]}
        t0 = time.perf_counter()
        i, question = _turn(state["messages"])
        evidence = "\n\n".join(
            m.text[:3000] for m in state["messages"][i:] if isinstance(m, ToolMessage)
        )
        draft = state["messages"][-1].text
        msg = await model.ainvoke([
            SystemMessage(REFLECT_PROMPT),
            HumanMessage(f"Question:\n{question}\n\nTool results:\n{evidence or '(none)'}"
                         f"\n\nDraft answer:\n{draft}"),
        ])
        ok, critique = parse_verdict(msg.text)
        upd = llm_update(state, "reflect", msg, t0, verdict="ok" if ok else critique[:300])
        if ok:
            return upd
        feedback = HumanMessage(f"Reviewer feedback: {critique} Revise your answer.",
                                name=REVIEWER)
        return {**upd, "messages": [feedback], "reflections": state["reflections"] + 1}

    async def finalize(state: State) -> dict:
        reason = state["stop_reason"]
        if not reason:
            return {"trace": [record(state, "finalize")]}
        t0 = time.perf_counter()
        system = SystemMessage(SYSTEM_PROMPT.format(today=date.today().isoformat()))
        msg = await no_tools.ainvoke(
            [system, *state["messages"], HumanMessage(FINALIZE_PROMPT.format(reason=reason))]
        )
        upd = llm_update(state, "finalize", msg, t0, stop_reason=reason)
        return {**upd, "messages": [AIMessage(msg.text + limit_note(reason))]}

    g = StateGraph(State)
    for name, fn in [("agent", agent), ("tools", tools), ("guard", guard),
                     ("reflect", reflect), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent)
    g.add_edge("tools", "guard")
    g.add_conditional_edges("guard", route_after_guard)
    g.add_conditional_edges("reflect", route_after_reflect)
    g.add_edge("finalize", END)
    return g.compile(checkpointer=InMemorySaver())


# --- MCP wiring + entry points --------------------------------------------------------------


async def load_tools(stack: AsyncExitStack) -> list[BaseTool]:
    """Open persistent MCP sessions (one server process each) and return their tools."""
    servers = {
        "filings": {"transport": "stdio", "command": sys.executable,
                    "args": ["-m", "src.mcp_server"], "cwd": str(ROOT),
                    "session_kwargs": {"read_timeout_seconds": TOOL_TIMEOUT}},
    }
    if settings.tavily_api_key:
        # Only what npx needs: the third-party server never sees our other keys.
        env = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
        servers["tavily"] = {"transport": "stdio", "command": "npx",
                             "args": ["-y", "tavily-mcp"],
                             "env": {**env, "TAVILY_API_KEY": settings.tavily_api_key},
                             "session_kwargs": {"read_timeout_seconds": TOOL_TIMEOUT}}
    else:
        print("TAVILY_API_KEY not set: web search disabled", file=sys.stderr)
    client = MultiServerMCPClient(servers)
    tools = []
    for name in servers:
        session = await stack.enter_async_context(client.session(name))
        tools += await load_mcp_tools(session)
    return [t for t in tools if not t.name.startswith("tavily") or t.name in WEB_TOOLS]


_agent = None
_stack: AsyncExitStack | None = None
_lock: asyncio.Lock | None = None


async def get_agent():
    """Build the graph once per process (MCP sessions are bound to the running event loop)."""
    global _agent, _stack, _lock
    _lock = _lock or asyncio.Lock()
    async with _lock:  # concurrent first requests must not start two sets of servers
        if _agent is None:
            stack = AsyncExitStack()
            try:
                tools = await load_tools(stack)
            except BaseException:
                await stack.aclose()  # same task that opened it: stop half-started servers
                raise
            model = ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key,
                             temperature=0.1)
            _agent, _stack = build_graph(model, tools), stack
    return _agent


def _drop_agent() -> None:
    """Forget a broken agent so the next request reconnects."""
    global _agent, _stack
    # ponytail: old server processes are orphaned, not closed (anyio can't close the stack
    # from another task); fine for rare transport failures, use a session-owner task if frequent
    _agent, _stack = None, None


async def close_agent() -> None:
    global _agent, _stack, _lock
    if _stack:
        await _stack.aclose()
    _agent, _stack, _lock = None, None, None


async def run(question: str, thread_id: str) -> RunResult:
    if not question.strip():
        raise ValueError("Question cannot be empty")
    graph = await get_agent()
    run_id = uuid.uuid4().hex
    t0 = time.perf_counter()
    state = await graph.ainvoke(
        {"messages": [HumanMessage(question)], "thread_id": thread_id, "run_id": run_id,
         "steps": 0, "tool_calls": 0, "tokens": 0, "cost_usd": 0.0, "reflections": 0,
         "stop_reason": None},
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": 50},
    )
    trace = [r for r in state["trace"] if r["run_id"] == run_id]  # trace spans the thread
    latency = int((time.perf_counter() - t0) * 1000)
    log_step({"thread_id": thread_id, "run_id": run_id, "node": "run_summary",
              "latency_ms": latency, "tokens": state["tokens"],
              "cost_usd": round(state["cost_usd"], 6), "stop_reason": state["stop_reason"]})
    last_ai = next(m for m in reversed(state["messages"]) if isinstance(m, AIMessage))
    answer = clean_answer(last_ai.text)
    return RunResult(
        answer=answer, stop_reason=state["stop_reason"], steps=state["steps"],
        tool_calls=state["tool_calls"], tokens=state["tokens"], cost_usd=state["cost_usd"],
        latency_ms=latency, tools_used=[r["tool"] for r in trace if r["node"] == "tools"],
        trace=trace,
    )


async def _cli(args: list[str]) -> None:
    thread = uuid.uuid4().hex
    try:
        questions = [" ".join(args)] if args else None
        while True:
            q = questions.pop() if questions else (None if args else input("\nyou> "))
            if q is None:
                break
            if not q.strip():
                continue
            r = await run(q, thread)
            print(f"\n{r.answer}\n\n[{r.steps} steps, {r.tool_calls} tool calls "
                  f"({', '.join(r.tools_used) or 'none'}), {r.tokens} tokens, "
                  f"${r.cost_usd:.4f}, {r.latency_ms} ms"
                  f"{', stopped: ' + r.stop_reason if r.stop_reason else ''}]")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        await close_agent()


if __name__ == "__main__":
    asyncio.run(_cli(sys.argv[1:]))
