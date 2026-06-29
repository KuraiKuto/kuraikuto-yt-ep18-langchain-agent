"""Section: "typed arguments / a tool the agent loves".

Type hints on a tool's arguments become the input schema the model fills in.
The clearer your types (and your docstring), the more reliably the model calls
your tool. You can also pass an explicit Pydantic `args_schema` for full
control. Both tools below hit the same real API.

A good tool: a clear action-verb name, typed arguments, a docstring written
for the model, does exactly one thing, and returns clean, readable data.
"""

from datetime import date

import httpx
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.tools import tool

API = "https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json"


def _recent_results(team: str, last_n: int) -> str:
    """Real form lookup, shared by both tool definitions below."""
    r = httpx.get(API, timeout=10.0)
    r.raise_for_status()
    cutoff = date.today().isoformat()
    played = [m for m in r.json()["matches"]
              if team.lower() in (m["team1"].lower(), m["team2"].lower())
              and m.get("score", {}).get("ft") and m["date"] < cutoff]
    played.sort(key=lambda m: m["date"], reverse=True)
    if not played:
        return f"No completed matches yet for {team}."
    out = []
    for m in played[:last_n]:
        home = m["team1"].lower() == team.lower()
        gf, ga = m["score"]["ft"] if home else m["score"]["ft"][::-1]
        opponent = m["team2"] if home else m["team1"]
        out.append(("W" if gf > ga else "D" if gf == ga else "L") + f" vs {opponent} ({gf}-{ga})")
    return f"{team} recent form: " + ", ".join(out)


# type hints alone already define the input schema (team: str, last_n: int = 5)
@tool
def get_form(team: str, last_n: int = 5) -> str:
    """Get a team's recent World Cup results (W/D/L), most recent first."""
    return _recent_results(team, last_n)


# --- or define an explicit schema for full control over the inputs ----------
class FormQuery(BaseModel):
    team: str = Field(description="the team to look up")
    last_n: int = Field(default=5, description="how many recent results")


@tool(args_schema=FormQuery)
def get_form_explicit(team: str, last_n: int = 5) -> str:
    """Get a team's recent World Cup results (W/D/L), most recent first."""
    return _recent_results(team, last_n)


agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[get_form],
    system_prompt="You are a World Cup assistant.",
)

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "How has Brazil been playing in their last 3?"}]}
    )
    print(result["messages"][-1].content)
