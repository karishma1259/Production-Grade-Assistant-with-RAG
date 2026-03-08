import json
import numpy as np
from embeddings import get_embedding

vector_db = []

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def load_docs():

    global vector_db

    with open("docs.json") as f:
        docs = json.load(f)

    for doc in docs:
        text = doc["content"]
        emb = get_embedding(text)

        vector_db.append({
            "text": text,
            "embedding": emb
        })

def search(query, top_k=3):

    query_emb = get_embedding(query)

    scores = []

    for doc in vector_db:

        score = cosine_similarity(query_emb, doc["embedding"])

        scores.append((score, doc["text"]))

    scores.sort(reverse=True)

    return scores[:top_k]
