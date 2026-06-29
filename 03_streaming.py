"""Section: "see it think (streaming)".

`stream` with `stream_mode="updates"` emits one chunk per step of the loop:
the model deciding to call a tool, the tool result coming back, the final
answer. When an agent does something weird, this is where the bug is obvious.
"""

from langchain.agents import create_agent
from worldcup_tools import get_matches

agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[get_matches],
    system_prompt="You are a World Cup assistant.",
)

if __name__ == "__main__":
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": "What World Cup matches does France have?"}]},
        stream_mode="updates",
    ):
        print(chunk)
