"""Section: "give it memory".

A checkpointer saves the conversation between calls. Pass the same `thread_id`
and the agent remembers the earlier turns, so "when do they play next?" knows
"they" means the team you mentioned before.

InMemorySaver keeps state in RAM (great for a demo). For state that survives
restarts and crashes, use a DB-backed saver (e.g. langgraph's SQLite/Postgres
checkpointers).
"""

from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from worldcup_tools import get_matches, today

agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[get_matches, today],
    system_prompt="You are a World Cup assistant.",
    checkpointer=InMemorySaver(),
)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "1"}}

    agent.invoke({"messages": [{"role": "user", "content": "I support France."}]}, config)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "When do they play next?"}]},
        config,  # same thread_id -> same conversation
    )
    print(result["messages"][-1].content)
