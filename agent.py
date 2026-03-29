from llm import generate
import time
ROUTER_PROMPT = """
You are a routing agent in a quick commerce business system.

Classify the query into ONE agent:

1. demand_agent → questions about trends, growth, decline, performance, analysis of orders or sales
2. inventory_agent → questions about stock levels, availability, restocking, supply issues
3. sentiment_agent → questions about customer reviews, complaints, feedback
4. general_agent → anything else

Important distinctions:
- Questions about "growth", "drop", "increase", "trend", "performance" → demand_agent
- Questions about "stock", "availability", "out of stock", "restock" → inventory_agent
- Even if "products" is mentioned, focus on INTENT, not keywords

Examples:

Query: Which products are driving growth?
Answer: demand_agent

Query: Which products are out of stock?
Answer: inventory_agent

Query: Why are orders increasing?
Answer: demand_agent

Query: What items need restocking?
Answer: inventory_agent

Query: What are customers complaining about?
Answer: sentiment_agent

Return ONLY the agent name.
"""
AGENTS = [
    "demand_agent",
    "inventory_agent",
    "sentiment_agent",
    "general_agent"
]

def route_query(query):
    prompt = ROUTER_PROMPT + f"\nQuery: {query}\nAnswer:"
    
    response = generate(prompt).strip().lower()
    
    # Safety check
    if response not in AGENTS:
        return "general_agent"
    
    return response

def fallback_router(query):
    query = query.lower()

    # Demand intent
    if any(word in query for word in [
        "growth", "increase", "decrease", "drop", "trend",
        "performance", "why", "sales", "demand"
    ]):
        return "demand_agent"

    # Inventory intent
    if any(word in query for word in [
        "stock", "inventory", "restock", "available",
        "out of stock", "availability"
    ]):
        return "inventory_agent"

    # Sentiment intent
    if any(word in query for word in [
        "review", "complaint", "feedback", "customer"
    ]):
        return "sentiment_agent"

    return "general_agent"

def smart_router(query):
    try:
        agent = route_query(query)
    except Exception as e:
        print("Exception :" ,e)
        agent = fallback_router(query)
    
    return agent

def orchestrator(query):
    from demand_sub_agent import demand_agent
    from inventory_sub_agent import inventory_agent
    from sentiment_sub_agent import sentiment_agent

    agent = smart_router(query)
    print("Routed to Agent : ", agent)
    if agent == "demand_agent":
        return "Response : /n " + demand_agent(query)
    elif agent == "inventory_agent":
        return inventory_agent(query)
    elif agent == "sentiment_agent":
        return sentiment_agent(query)
    else:
        return "Such Queries are not Handled Yet."
    

queries = [
    "What are customers complaining about?",
    "Which products should we restock?",
    "Why did orders drop last week?",
    "Which products are driving growth?"
]

#   "Which products should we restock?",
#     "What are customers complaining about?",

for q in queries:
    print("============")
    print("query : ",q)
    print(orchestrator(q))
    time.sleep(20)