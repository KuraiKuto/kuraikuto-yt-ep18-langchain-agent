"""Section: "steer it (the system prompt)".

The system prompt is one of your primary controls. Be explicit about when to
use tools and what to do when a request is ambiguous, and the agent stops
guessing. Here "they" has no referent, so the steering makes it ask which team
rather than pick one at random.
"""

from langchain.agents import create_agent
from worldcup_tools import get_matches

agent = create_agent(
    "anthropic:claude-sonnet-4-6",
    tools=[get_matches],
    system_prompt=(
        "You are a World Cup assistant. "
        "Always call get_matches for fixture questions instead of guessing. "
        "Ask which team if it's unclear."
    ),
)

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "When do they play next?"}]}
    )
    # With the steering above, the agent should ask which team rather than guess.
    print(result["messages"][-1].content)
