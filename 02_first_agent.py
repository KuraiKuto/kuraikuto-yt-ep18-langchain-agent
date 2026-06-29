"""Section: "build the agent" + "run it".

create_agent wires a model + tools + a system prompt into a reason -> act ->
observe loop. Then `invoke` runs the loop and the reply is the content of the
very last message. get_matches hits a real JSON API (see worldcup_tools.py).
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
    print(result["messages"][-1].content)
