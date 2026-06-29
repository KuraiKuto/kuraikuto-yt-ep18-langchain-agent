"""Section: "a model alone can't reach live data".

A bare model can talk, but on its own it cannot act. Ask it about a live
fixture and it has no way to look it up: a well-aligned model will tell you it
can't check real-time data, a weaker one may just guess. Either way you don't
get the real answer. That gap is what an agent closes.
"""

from langchain.chat_models import init_chat_model

model = init_chat_model("anthropic:claude-sonnet-4-6")

if __name__ == "__main__":
    response = model.invoke("Who does France play next?")
    # No tools, no live data -> it can't fetch the fixture: expect a refusal
    # ("I can't access real-time data") or, on weaker models, a guess.
    print(response.content)
