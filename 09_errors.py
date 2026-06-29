"""Section: "make it not crash (errors & limits)".

Two cheap safety nets for a tool that calls a real API:
  1. Catch failures inside the tool and RETURN a message instead of raising.
     Networks time out, endpoints go down or return junk; if the tool raises,
     it crashes the whole agent run. Returning a message lets the model read it
     and recover.
  2. recursion_limit caps how many steps the loop can take, so a confused agent
     can't spin forever (and run up a surprise 3am bill). Default is 25.
"""

import httpx
from langchain.agents import create_agent
from langchain.tools import tool

API = "https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json"


@tool
def get_matches(team: str) -> str:
    """Get a team's World Cup matches."""
    try:
        r = httpx.get(API, timeout=10.0)
        r.raise_for_status()
        rows = [m for m in r.json()["matches"]
                if team.lower() in (m["team1"].lower(), m["team2"].lower())]
        if not rows:
            return f"No World Cup matches found for {team}."
        return "\n".join(f"{m['date']}: {m['team1']} vs {m['team2']}" for m in rows)
    except Exception as e:
        return f"Couldn't fetch live data for {team}: {e}"


agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[get_matches],
    system_prompt="You are a World Cup assistant.",
)

if __name__ == "__main__":
    inputs = {"messages": [{"role": "user", "content": "What World Cup matches does France have?"}]}
    result = agent.invoke(inputs, {"recursion_limit": 10})
    print(result["messages"][-1].content)
