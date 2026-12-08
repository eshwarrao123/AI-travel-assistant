"""Demonstrates the supplied tools, not an agent implementation."""

import json

from mock_tools import calculate_quote, get_cancellation_policy, search_availability


if __name__ == "__main__":
    result = search_availability("Goa", "2027-01-12", "2027-01-14", 2)
    hotel = result["results"][0]
    quote = calculate_quote(hotel["hotel_id"], hotel["rate_id"], "2027-01-12", "2027-01-14", 2)
    policy = get_cancellation_policy(hotel["hotel_id"], hotel["rate_id"], "2027-01-12")
    print(json.dumps({"availability": result, "quote": quote, "cancellation": policy}, indent=2))
