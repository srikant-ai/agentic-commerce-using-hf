import pandas as pd
from llm import generate 
import numpy as np

product_demand = pd.read_csv("product_demand.csv")
inventory_risk = pd.read_csv("inventory_risk.csv")

def get_high_risk_products(inventory_risk, top_n=5):
    high_risk = inventory_risk.sort_values(
        by="risk_score", ascending=False
    ).head(top_n)
    
    return high_risk

def detect_inventory_intent(query):
    query = query.lower()

    if "restock" in query:
        return "restock"
    elif "out of stock" in query or "availability" in query:
        return "availability"
    else:
        return "general"
    
def classify_inventory_risk(df):
    df["risk_level"] = "low"
    
    df.loc[df["risk_score"] > df["risk_score"].quantile(0.75), "risk_level"] = "high"
    df.loc[
        (df["risk_score"] > df["risk_score"].quantile(0.5)) &
        (df["risk_score"] <= df["risk_score"].quantile(0.75)),
        "risk_level"
    ] = "medium"
    
    return df

def generate_inventory_insight(query, inventory_risk):
    intent = detect_inventory_intent(query)

    top_products = get_high_risk_products(inventory_risk)

    insights = []

    for _, row in top_products.iterrows():
        insights.append(
            f"{row['product_name']} (orders: {int(row['orders'])}, "
            f"reorder rate: {row['reorder_rate']:.2f})"
        )

    product_stats = "; ".join(insights)

    if intent == "restock":
        return f"""
        The following products should be prioritized for restocking:
        {product_stats}.

        These items show high demand and strong reorder behavior, indicating
        a high likelihood of stock depletion if not replenished.
        """

    elif intent == "availability":
        return f"""
        Products such as {product_stats} are at high risk of going out of stock.

        Their high order volume combined with strong reorder rates suggests
        potential availability issues.
        """

    else:
        return f"""
        Several products show elevated inventory risk, including:
        {product_stats}.

        These patterns indicate sustained demand and the need for proactive
        inventory planning.
        """
    
def inventory_agent(query):
    insight = generate_inventory_insight(query, inventory_risk)
    print("insight : ",insight)
    INVENTORY_AGENT_PROMPT = """
                                You are an inventory analyst for a quick commerce company.

                                Your job is to analyze product demand and inventory risk, and provide data-backed business insights.

                                You will be given:
                                - A list of high-risk products
                                - Metrics such as order volume and reorder rate

                                Guidelines:
                                - ALWAYS support insights with numbers (orders, reorder rate, or relative comparisons)
                                - Highlight only the most important 2–3 products
                                - Explain WHY these products are at risk using the data
                                - Provide a clear recommendation (e.g., restock, monitor, prioritize)

                                Important:
                                - Do NOT mention technical fields like "risk_score"
                                - Do NOT invent numbers
                                - If stock data is unavailable, infer risk from demand + reorder patterns

                                Response structure:
                                1. Key observation (with stats)
                                2. Products involved (with metrics)
                                3. Actionable recommendation

                                Tone:
                                - Professional
                                - Business-focused
                                - Concise (3–5 lines max)

                                If the user’s assumption is incorrect, politely correct them using data.
                                """
    prompt = f"""
    {INVENTORY_AGENT_PROMPT}

    Data Insight:
    {insight}

    User Question:
    {query}

    Provide a clear, concise business explanation.
    """
    return generate(prompt)