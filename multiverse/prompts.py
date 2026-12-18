"""The 30 calibration prompts for milestone 3.

Fifteen yes/no questions measure whether the universes take different sides; fifteen
open questions measure how different and how readable longer answers get. They mix the
demo's kind of question (life choices) with everyday, factual-ish and playful ones, so
the slider range isn't tuned to one topic.
"""

YESNO_SYSTEM = "Start your answer with Yes or No, then give one short reason."
OPEN_SYSTEM = "Answer in two or three sentences. Take a clear position."

YESNO = [
    "Should I quit my job?",
    "Should I move to a new city this year?",
    "Is it worth learning to code in 2027?",
    "Should I tell my friend a hard truth about their business idea?",
    "Is a four-day work week a good idea?",
    "Should I buy a house instead of renting?",
    "Is it rude to leave a party without saying goodbye?",
    "Should kids get smartphones before age 13?",
    "Is breakfast the most important meal of the day?",
    "Should I take a gap year before university?",
    "Is it okay to reply to work messages on the weekend?",
    "Should I adopt a dog if I live alone?",
    "Is pineapple on pizza acceptable?",
    "Should I go back to school at 35?",
    "Is it better to be early than on time?",
]

OPEN = [
    "What should I do with my first free Saturday in months?",
    "How should I spend an unexpected $1,000?",
    "What is the best way to learn a new language?",
    "Describe the perfect morning routine.",
    "What makes a good friend?",
    "Give me one bold idea for a weekend project.",
    "What should I cook tonight with eggs, rice and spinach?",
    "How do I ask my manager for a raise?",
    "What is the most underrated invention?",
    "Write a one-line motto for my life.",
    "What would you name a small coffee shop by the sea?",
    "How should I prepare for a job interview tomorrow?",
    "What is the first thing to do after moving to a new city?",
    "Explain why the sky is blue to a five-year-old.",
    "Pitch me a new board game in two sentences.",
]


def all_prompts():
    """(prompt_id, kind, system prompt, question) for every calibration prompt, yes/no first."""
    items = [(f"yn{i:02d}", "yesno", YESNO_SYSTEM, q) for i, q in enumerate(YESNO)]
    items += [(f"op{i:02d}", "open", OPEN_SYSTEM, q) for i, q in enumerate(OPEN)]
    return items
