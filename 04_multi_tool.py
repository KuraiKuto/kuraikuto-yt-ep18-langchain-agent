"""Section: "give it a second tool (chaining)".

With several tools, the agent chains them on its own. To answer "how is France's
next opponent playing?" it has to: check today's date, look up France's fixtures
to find the next opponent, then pull that opponent's form, and combine the lot.
Same reason -> act -> observe loop, running around a few times.
"""

from langchain.agents import create_agent
from worldcup_tools import get_matches, get_form, today

agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[get_matches, get_form, today],
    system_prompt="You are a World Cup assistant.",
)

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [
            {"role": "user", "content": "How has France's next opponent been playing?"}
        ]}
    )
    print(result["messages"][-1].content)
