# Build your first AI agent: LangChain (World Cup assistant)

Companion code for the **KuraiKuto** video *Build your first LangChain agent*.

Every file is one section of the video. They use the modern LangChain v1 API,
[`create_agent`](https://python.langchain.com/docs/), the simplest way to stand
up an agent. The tools hit a **real JSON API** (the free [openfootball](https://github.com/openfootball)
World Cup dataset, no key needed), so the examples run end to end. You only need
an Anthropic API key.

## Setup

```bash
pip install -U "langchain[anthropic]"      # or: pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."      # get one at console.anthropic.com
```

Then run any file:

```bash
python 02_first_agent.py
```

> The examples use the model `anthropic:claude-sonnet-4-6`. Swap it for any
> model string LangChain supports (e.g. `openai:gpt-...`) and install the
> matching provider package.

## The files, in video order

| File | Section | What it shows |
|------|---------|---------------|
| `01_plain_model.py`     | a model alone makes things up | a bare model invents a live answer (the gap an agent fills) |
| `02_first_agent.py`     | build it + run it | `create_agent(model, tools, system_prompt)` then `invoke` |
| `03_streaming.py`       | see it think | `stream(stream_mode="updates")`, one chunk per loop step |
| `04_multi_tool.py`      | a second tool | the agent chains `today` → `get_matches` → `get_form` on its own |
| `05_system_prompt.py`   | steer it | the system prompt as a primary control |
| `06_real_api_tool.py`   | make it real | a real `httpx` tool, walked through line by line |
| `07_structured_output.py` | structured output | a Pydantic `response_format` → typed, validated fields |
| `08_memory.py`          | give it memory | a checkpointer + `thread_id` to remember a conversation |
| `09_errors.py`          | don't crash | `try/except` in the tool + `recursion_limit` on the loop |
| `10_inspect.py`         | debug it | read `result["messages"]`, most of debugging an agent |
| `11_typed_args.py`      | a tool the agent loves | typed args become the input schema; explicit schema too |
| `worldcup_tools.py`     | shared | the shared real tools: `get_matches`, `get_form`, `today` |

## The mental model

An agent is **a model in a loop**: `reason → act → observe`, repeat until it
has an answer. `create_agent` wires a model, your tools, and that loop
together. Everything else here (streaming, chaining, structured output,
memory, error handling) is a layer on top of the same loop.

## Notes

- The tools call the openfootball World Cup JSON dataset over HTTP. Its 2026
  fixtures are community-maintained sample data (not official live results), but
  it is real JSON over a real network call. Swap in any JSON API and adapt the
  parsing. `get_form` is derived from the same data (past results' scores).
- `today()` exists because the model has no reliable sense of the current date.
  Give it that tool and it can work out "the next match" itself by combining it
  with `get_matches`. That's the chaining you see in `04`.
- `create_agent` builds a LangGraph graph under the hood. Reach for LangGraph
  directly when you need fixed multi-step pipelines, branching between
  specialized agents, or human approval mid-loop.
- Imports follow LangChain v1. If your install errors on `from langchain.tools
  import tool`, use `from langchain_core.tools import tool` instead.
- A bare model has no live data: a well-aligned one will tell you it can't
  check real-time info (rather than inventing an answer), as `01_plain_model.py`
  notes. Either way it can't fetch the fixture. That's the gap the agent fills.

## License

MIT. Use it, change it, ship it.
