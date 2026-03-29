import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np

# Example (adjust filename)
df = pd.read_csv("7817_1.csv",sep=',')

# Keep only needed columns
df = df[["reviews.text", "reviews.rating"]]
df = df.dropna()

import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text

df["clean_review"] = df["reviews.text"].apply(clean_text)

def get_sentiment(rating):
    if rating >= 4:
        return "positive"
    elif rating == 3:
        return "neutral"
    else:
        return "negative"

df["sentiment"] = df["reviews.rating"].apply(get_sentiment)

topics = {
    "delivery": [
        "late", "delay", "delayed", "shipping", "shipment", "arrived late",
        "never arrived", "not delivered", "missing package", "lost package",
        "delivery time", "slow delivery", "fast delivery", "on time", "courier"
    ],

    "quality": [
        "bad", "poor", "low quality", "cheap quality", "defective",
        "broken", "damaged", "not working", "malfunction", "faulty",
        "wear", "tear", "expired", "stale", "fake", "counterfeit"
    ],

    "packaging": [
        "packaging", "package", "box", "seal", "leak", "leaking",
        "torn", "open box", "bad packaging", "improper packaging",
        "well packed", "secure packaging"
    ],

    "price": [
        "expensive", "cheap", "cost", "price", "overpriced",
        "worth it", "value for money", "not worth", "too costly",
        "discount", "offer", "deal"
    ],

    "service": [
        "support", "customer service", "help", "no response",
        "unresponsive", "rude", "bad service", "good service",
        "refund", "replacement", "return", "exchange",
        "complaint", "issue resolution"
    ],

    "product_usability": [
        "easy to use", "difficult", "hard to use", "instructions",
        "manual", "setup", "installation", "user friendly",
        "complicated", "confusing"
    ],

    "product_features": [
        "features", "functionality", "performance", "speed",
        "battery", "durability", "design", "size", "color",
        "fit", "compatibility"
    ],

    "availability": [
        "out of stock", "unavailable", "not available",
        "stock issue", "backorder"
    ],

    "delivery_experience": [
        "delivery boy", "courier behavior", "rude delivery",
        "professional delivery", "contactless delivery"
    ],

    "returns_refunds": [
        "refund", "money back", "return process", "replacement",
        "return denied", "refund delayed", "no refund"
    ]
}
def assign_topic(text):
    for topic, keywords in topics.items():
        for word in keywords:
            if word in text:
                return topic
    return "other"

df["topic"] = df["clean_review"].apply(assign_topic)

complaints = df[df["sentiment"] == "negative"]

topic_summary = complaints["topic"].value_counts().reset_index()
topic_summary.columns = ["topic", "count"]

df["rag_text"] = (
    "Review: " + df["clean_review"] +
    " | Sentiment: " + df["sentiment"] +
    " | Topic: " + df["topic"]
)

documents = df["rag_text"].tolist()
print(documents)

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(documents, show_progress_bar=True)

import pickle

with open('review_embeddings.pkl', 'wb') as file:
    pickle.dump(embeddings, file)
