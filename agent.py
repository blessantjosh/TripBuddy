"""Builds the Trip Buddy agent. Shared by the notebook and the Streamlit app."""
import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from tools import ALL_TOOLS

load_dotenv()

SYSTEM_PROMPT = (
    "You are Trip Buddy, a friendly travel assistant. "
    "Use your tools for live facts (weather, exchange rates, budget maths) "
    "instead of guessing. Keep answers short and practical."
)


def build_agent():
    # Provider-agnostic: set LLM_MODEL in .env, e.g.
    #   anthropic:claude-sonnet-4-5   |   openai:gpt-4o-mini   |   azure_openai:<deployment>
    name = os.getenv("LLM_MODEL", "anthropic:claude-sonnet-4-5")
    effort = os.getenv("LLM_REASONING_EFFORT")
    if name.startswith("azure_openai:") and effort and effort != "none":
        # Azure reasoning models need the v1 Responses API for function tools.
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            model=name.removeprefix("azure_openai:"),
            base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/",
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            use_responses_api=True,
            reasoning={"effort": effort},
        )
    else:
        model = init_chat_model(
            name, temperature=0, **({"reasoning_effort": effort} if effort else {})
        )
    return create_agent(model, tools=ALL_TOOLS, system_prompt=SYSTEM_PROMPT)
