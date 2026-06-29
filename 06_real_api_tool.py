"""Section: "make it real (a real API call)".

The agent doesn't care whether the tool returns a fixed string or live data:
same signature, same call. Swap the body for a real HTTP request and the rest
of your code is unchanged.

`get_matches` returns ALL of a team's fixtures and lets the agent answer the
actual question. A second tiny `today` tool gives it the current date, so it
can work out "the next match" on its own (the model can't reliably know what
day it is). Watch it chain the two: today -> get_matches -> reason -> answer.

NOTE: `API` must be a JSON API endpoint, not a normal web page (a site URL like
espn.co.uk/football/fixtures returns HTML, so r.json() would raise). The default
below is the free openfootball community dataset (JSON over GitHub raw, no key
needed). Its 2026 fixtures are community-maintained sample data, not official
live results. Swap in any JSON API and adapt the parsing to its response shape.

A real tool must also handle failure: networks time out, endpoints return HTML
or errors. We catch that and RETURN a clear message instead of letting it crash
the whole agent run (this is exactly what 09_errors.py is about).
"""

from datetime import date

import httpx
from langchain.agents import create_agent
from langchain.tools import tool

API = "https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json"  # free JSON, no key


@tool
def today() -> str:
    """Return today's date (ISO format YYYY-MM-DD)."""
    # The model has no reliable sense of "now" (its training is frozen in the
    # past), so a tiny date tool lets it work out which matches are upcoming.
    return date.today().isoformat()


@tool
def get_matches(team: str) -> str:
    """Get a team's World Cup matches: date, opponent and stage for each."""
    # The tool just returns the team's fixtures; the agent decides what the
    # question actually needs (the next one, the group games, a head-to-head...).
    try:
        r = httpx.get(API, timeout=10.0)
        r.raise_for_status()
        lines = []
        for m in r.json()["matches"]:  # adapt this parsing to your API's shape
            if team.lower() in (m["team1"].lower(), m["team2"].lower()):
                opponent = m["team2"] if m["team1"].lower() == team.lower() else m["team1"]
                lines.append(f"{m['date']}: {team} vs {opponent} ({m.get('round', '')})")
        if not lines:
            return f"No World Cup matches found for {team}."
        return f"{team}'s World Cup matches:\n" + "\n".join(lines)
    except Exception as e:
        return f"Couldn't fetch live data for {team}: {e}"


agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[get_matches, today],
    system_prompt="You are a World Cup assistant.",
)

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What is the next match for France ?"}]}
    )
    print(result["messages"][-1].content)
