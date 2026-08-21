"""
tools.py
Custom Python tools attached to the Travel Planning Agent.
"""

import random
from agents import function_tool


@function_tool
def fetch_hotels(destination: str, max_price_per_night: int) -> str:
    """
    Fetches a dummy list of hotels for a given destination within a
    max nightly budget. In a real app this would call a live API
    (Booking.com, Skyscanner, etc.). Here we simulate the response.

    Args:
        destination: The city or country the user wants to stay in.
        max_price_per_night: The max the user is willing to pay per night (USD).
    """
    dummy_hotels = [
        {"name": "Budget Inn Downtown", "price": random.randint(20, 40)},
        {"name": "Comfort Stay Suites", "price": random.randint(41, 70)},
        {"name": "Grand Plaza Hotel", "price": random.randint(71, 120)},
        {"name": "Luxury Palace Resort", "price": random.randint(121, 250)},
    ]

    affordable = [h for h in dummy_hotels if h["price"] <= max_price_per_night]

    if not affordable:
        return (
            f"No hotels found in {destination} under ${max_price_per_night}/night. "
            f"Cheapest available is {min(dummy_hotels, key=lambda h: h['price'])['name']} "
            f"at ${min(h['price'] for h in dummy_hotels)}/night."
        )

    result_lines = [f"Hotels in {destination} under ${max_price_per_night}/night:"]
    for h in affordable:
        result_lines.append(f"- {h['name']}: ${h['price']}/night")

    return "\n".join(result_lines)


@function_tool
def fetch_local_food_spots(destination: str) -> str:
    """
    Returns a dummy list of budget-friendly local food spots for a destination.
    Useful when the agent needs to swap a premium dining option for something cheaper.

    Args:
        destination: The city or country to find food spots in.
    """
    spots = [
        "Local street food market (avg $3-5/meal)",
        "Traditional family-run diner (avg $6-10/meal)",
        "Popular food truck cluster (avg $4-7/meal)",
    ]
    return f"Budget food spots in {destination}:\n" + "\n".join(f"- {s}" for s in spots)