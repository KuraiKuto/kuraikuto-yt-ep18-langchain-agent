"""Shared World Cup tools, backed by a real JSON API.

Data source: the free openfootball community dataset (JSON over GitHub raw, no
key needed). Its 2026 fixtures are community-maintained sample data, not official
live results, but it is real JSON over real HTTP, so the examples run end to end.

Tools:
  get_matches(team)        -> all of a team's fixtures (date, opponent, stage)
  get_form(team, last_n=5) -> a team's recent results (W/D/L), most recent first
  today()                  -> the current date (the model can't reliably know it)

Each tool returns a string and catches its own failures, so a bad network call
returns a clear message instead of crashing the agent (see 09_errors.py).
"""

from datetime import date

import httpx
from langchain.tools import tool

API = "https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json"

_cache = {}


def _matches():
    """Fetch the fixtures once, then serve them from a tiny cache."""
    if "matches" not in _cache:
        r = httpx.get(API, timeout=10.0)
        r.raise_for_status()
        _cache["matches"] = r.json()["matches"]
    return _cache["matches"]


def _team_matches(team):
    t = team.lower()
    return [m for m in _matches() if t in (m["team1"].lower(), m["team2"].lower())]


@tool
def get_matches(team: str) -> str:
    """Get a team's World Cup matches: date, opponent and stage for each."""
    try:
        rows = _team_matches(team)
        if not rows:
            return f"No World Cup matches found for {team}."
        lines = []
        for m in rows:
            opponent = m["team2"] if m["team1"].lower() == team.lower() else m["team1"]
            lines.append(f"{m['date']}: {team} vs {opponent} ({m.get('round', '')})")
        return f"{team}'s World Cup matches:\n" + "\n".join(lines)
    except Exception as e:
        return f"Couldn't fetch live data for {team}: {e}"


@tool
def get_form(team: str, last_n: int = 5) -> str:
    """Get a team's recent World Cup results (W/D/L), most recent first."""
    try:
        cutoff = date.today().isoformat()
        played = [
            m for m in _team_matches(team)
            if m.get("score", {}).get("ft") and m["date"] < cutoff
        ]
        played.sort(key=lambda m: m["date"], reverse=True)
        if not played:
            return f"No completed matches yet for {team}."
        out = []
        for m in played[:last_n]:
            home = m["team1"].lower() == team.lower()
            gf, ga = m["score"]["ft"] if home else m["score"]["ft"][::-1]
            opponent = m["team2"] if home else m["team1"]
            result = "W" if gf > ga else "D" if gf == ga else "L"
            out.append(f"{result} vs {opponent} ({gf}-{ga})")
        return f"{team} recent form: " + ", ".join(out)
    except Exception as e:
        return f"Couldn't fetch live data for {team}: {e}"


@tool
def today() -> str:
    """Return today's date (ISO format YYYY-MM-DD)."""
    # The model's training is frozen in the past, so it has no reliable sense of
    # "now". This lets it work out which matches are upcoming.
    return date.today().isoformat()
