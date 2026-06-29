"""Section: "structured output".

Pass a Pydantic model as `response_format` and the agent returns typed,
validated fields instead of a blob of text you have to parse. The parsed
object is at result["structured_response"]. No regex on text.

The agent still uses its tools (today + get_matches) to find the real next
match first, then fills the schema.
"""

from pydantic import BaseModel, Field
from langchain.agents import create_agent
from worldcup_tools import get_matches, today


class MatchPrediction(BaseModel):
    teams: str
    favorite: str = Field(description="likely winner")
    confidence: float


agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[get_matches, today],
    system_prompt="You are a World Cup assistant.",
    response_format=MatchPrediction,
)

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Predict France's next World Cup match."}]}
    )
    prediction = result["structured_response"]  # -> MatchPrediction(...)
    print(prediction)
    print("favorite:", prediction.favorite, "| confidence:", prediction.confidence)
