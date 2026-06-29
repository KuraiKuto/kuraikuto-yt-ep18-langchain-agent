"""Section: "debug it (read the messages)".

result["messages"] is the full transcript of the loop: the human turn, the AI
deciding to call a tool, the tool's result, and the final AI answer. Reading
this is most of debugging an agent: confirm the model actually called the tool
you expected, with the arguments you expected.
"""

from langchain.agents import create_agent
from worldcup_tools import get_matches

agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[get_matches],
    system_prompt="You are a World Cup assistant.",
)

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What World Cup matches does France have?"}]}
    )
    for m in result["messages"]:
        print(m)
