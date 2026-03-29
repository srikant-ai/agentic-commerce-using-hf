import pandas as pd
from llm import generate 
import numpy as np
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("./all-MiniLM-L6-v2-local")


df=pd.read_csv('review_embeddings.csv')
df["embedding"] = df["embedding"].apply(lambda x: np.array(eval(x)))

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_sentiment(rating):
    if rating <= 2:
        return "negative"
    elif rating == 3:
        return "neutral"
    else:
        return "positive"

df["sentiment"] = df["rating"].apply(get_sentiment)

def retrieve_reviews(query, top_k=5):
    # Encode query
    query_embedding = model.encode(query)

    # Compute similarity
    df["similarity"] = df["embedding"].apply(
        lambda x: cosine_similarity(query_embedding, x)
    )

    # Sort and get top results
    top_reviews = df.sort_values(
        by="similarity", ascending=False
    ).head(top_k)

    return top_reviews
    
def summarize_reviews(reviews):
    texts = reviews["review_text"].tolist()
    sentiments = reviews["sentiment"].value_counts()

    return texts, sentiments
    
def sentiment_agent(query):
    reviews = retrieve_reviews(query)
    texts, sentiments = summarize_reviews(reviews)
    SENTIMENT_AGENT_PROMPT = """
You are a customer insights analyst for a quick commerce company.

Your job is to analyze customer reviews and identify key issues and sentiments.

You will be given:
- A set of customer reviews
- Sentiment distribution

Guidelines:
- Identify common complaints or positive themes
- Highlight key issues (e.g., delivery, quality, pricing)
- Provide a concise summary
- Use evidence from reviews
- Focus more on negative sentiment (business critical)

Response structure:
1. Overall sentiment summary
2. Key issues/themes
3. Example insight

Keep it concise and business-focused.
"""
    prompt = f"""
    {SENTIMENT_AGENT_PROMPT}

    Reviews:
    {texts}
    
    Sentiment Distribution:
    {sentiments.to_dict()}
    
    User Question:
    {query}
    
    Final Answer:
    """
    return generate(prompt)