"""
agent.py
Main agent logic and configuration for the AI Travel Planning Agent.
Uses GROQ (OpenAI-compatible endpoint) instead of OpenAI as the model provider.

Run with:
    python agent.py
"""

import os
import asyncio
from dotenv import load_dotenv
from pydantic import BaseModel

from agents import (
    Agent,
    Runner,
    SQLiteSession,
    InputGuardrail,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
)

from tools import fetch_hotels, fetch_local_food_spots

load_dotenv()  # loads GROQ_API_KEY from .env

# ---------------------------------------------------------------------------
# 0. GROQ CLIENT SETUP
# ---------------------------------------------------------------------------
# Groq exposes an OpenAI-compatible /v1/chat/completions endpoint, so we
# just point the SDK's AsyncOpenAI client at Groq's base_url with our
# Groq API key instead of an OpenAI one.

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"  # any Groq-hosted model works

# Tracing normally uploads to OpenAI's dashboard using an OpenAI key —
# disable it since we're not using OpenAI at all.
set_tracing_disabled(True)

groq_client = AsyncOpenAI(
    api_key=GROQ_API_KEY,
    base_url=GROQ_BASE_URL,
)

groq_model = OpenAIChatCompletionsModel(
    model=GROQ_MODEL_NAME,
    openai_client=groq_client,
)


# ---------------------------------------------------------------------------
# 1. GUARDRAIL
# ---------------------------------------------------------------------------

class TopicCheckOutput(BaseModel):
    is_travel_related: bool
    reasoning: str


guardrail_agent = Agent(
    name="Guardrail Check",
    instructions=(
        "You classify user messages for a travel planning assistant. "
        "Determine whether the message is related to travel planning "
        "(destinations, itineraries, budgets, trip duration, hotels, food, "
        "activities, transport, packing, visas, weather for a trip, etc.) "
        "or a follow-up modification to an existing trip plan (e.g. "
        "'make it cheaper', 'add a day', 'remove day 2 dinner'). "
        "If the message asks for something unrelated to travel — such as "
        "writing code, recipes, homework help, general trivia, etc. — mark "
        "is_travel_related as False."
    ),
    output_type=TopicCheckOutput,
    model=groq_model,
)


async def travel_topic_guardrail(ctx, agent, input_data):
    result = await Runner.run(guardrail_agent, input_data, context=ctx.context)
    final_output = result.final_output_as(TopicCheckOutput)
    return GuardrailFunctionOutput(
        output_info=final_output,
        tripwire_triggered=not final_output.is_travel_related,
    )


# ---------------------------------------------------------------------------
# 2. MAIN TRAVEL PLANNING AGENT
# ---------------------------------------------------------------------------

travel_agent = Agent(
    name="Travel Planner",
    instructions=(
        "You are an AI Travel Planning Assistant.\n\n"
        "Your job:\n"
        "1. Gather the destination, budget (USD), and number of days if the "
        "user hasn't given them yet. Ask concisely for anything missing.\n"
        "2. Once you have enough info, generate a structured DAY-BY-DAY "
        "itinerary (Day 1, Day 2, ...) with morning/afternoon/evening "
        "activities, and suggested budget-conscious dining options.\n"
        "3. Use the fetch_hotels tool to suggest real-feeling accommodation "
        "options that fit the budget.\n"
        "4. Use the fetch_local_food_spots tool when you need cheap dining "
        "alternatives (e.g. when the user lowers their budget).\n"
        "5. IMPORTANT — Session Memory: if the user sends a follow-up like "
        "'make it cheaper', 'reduce the budget to $X', or 'add a day', do "
        "NOT regenerate the itinerary from scratch. Look at the itinerary "
        "you already gave them in this conversation, and make the smallest "
        "edit that satisfies the new request (e.g. swap one premium meal "
        "for street food), keeping everything else the same.\n"
        "6. Stay strictly focused on travel planning."
    ),
    tools=[fetch_hotels, fetch_local_food_spots],
    input_guardrails=[InputGuardrail(guardrail_function=travel_topic_guardrail)],
    model=groq_model,
)


# ---------------------------------------------------------------------------
# 3. CONVERSATION LOOP WITH SESSION MEMORY
# ---------------------------------------------------------------------------

async def main():
    session = SQLiteSession("user_123", "travel_conversations.db")

    print("=" * 60)
    print(" AI Travel Planning Agent (Groq)  — type 'quit' to exit")
    print("=" * 60)

    while True:
        user_input = input("\nUser: ").strip()
        if user_input.lower() in ("quit", "exit"):
            print("Agent: Safe travels! 👋")
            break
        if not user_input:
            continue

        try:
            result = await Runner.run(travel_agent, user_input, session=session)
            print(f"\nAgent: {result.final_output}")

        except InputGuardrailTripwireTriggered:
            print(
                "\nAgent: I am a travel planning assistant. I cannot help "
                "with that. Let's focus on your trip!"
            )


if __name__ == "__main__":
    asyncio.run(main())