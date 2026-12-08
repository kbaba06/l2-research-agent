"""Gradio UI: ingest 10-K PDFs, then chat with the research agent (memory per browser session)."""

import html

import gradio as gr

from src.agent import RunResult, run
from src.kb import AlreadyIngestedError, ingest


def handle_upload(file_path: str | None) -> str:
    if not file_path:
        return "No file uploaded."
    try:
        r = ingest(file_path)
    except (AlreadyIngestedError, ValueError) as e:
        return str(e)
    return f"Ingested **{r['file']}** ({r['company']}): {r['pages']} pages, {r['chunks']} chunks."


def format_reply(r: RunResult) -> str:
    """Answer followed by a collapsed list of the steps the agent took."""
    rows = []
    for t in r.trace:
        detail = t.get("args") or t.get("verdict") or t.get("stop_reason") or ""
        tool = t.get("tool") or ""
        rows.append(f"<li><b>{t['node']}</b> {html.escape(tool)} {html.escape(str(detail))}"
                    f" <i>{t.get('latency_ms', '')} ms</i></li>")
    stop = f" · stopped: {html.escape(r.stop_reason)}" if r.stop_reason else ""
    summary = (f"Steps · {r.tool_calls} tool calls · {r.tokens:,} tokens · "
               f"${r.cost_usd:.4f} · {r.latency_ms / 1000:.1f}s{stop}")
    return f"{r.answer}\n\n<details><summary>{summary}</summary><ul>{''.join(rows)}</ul></details>"


async def handle_chat(message: str, history, request: gr.Request) -> str:
    try:
        return format_reply(await run(message, thread_id=request.session_hash))
    except Exception as e:
        return f"Error: {e}"


with gr.Blocks(title="10-K Research Agent") as app:
    gr.Markdown("# 10-K Research Agent\nIngest Form 10-K PDFs, then ask research questions.")
    with gr.Row():
        file_input = gr.File(label="10-K PDF", file_types=[".pdf"], type="filepath")
        status = gr.Markdown()
    gr.Button("Ingest", variant="primary").click(handle_upload, file_input, status)
    gr.ChatInterface(handle_chat)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7860)  # local only: it spends API credit
