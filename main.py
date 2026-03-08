from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from rag import load_docs, search

app = FastAPI()

client = OpenAI(api_key="YOUR_API_KEY")

load_docs()

sessions = {}

class ChatRequest(BaseModel):
    sessionId: str
    message: str


def build_prompt(context, history, question):

    prompt = f"""
You are a helpful assistant.

Use ONLY the context below to answer the question.

If the answer is not available say:
"I don't have enough information."

Context:
{context}

Conversation:
{history}

Question:
{question}

Answer:
"""

    return prompt


@app.post("/api/chat")
def chat(req: ChatRequest):

    results = search(req.message)

    context = "\n".join([r[1] for r in results])

    history = ""

    if req.sessionId in sessions:
        history = str(sessions[req.sessionId][-5:])

    prompt = build_prompt(context, history, req.message)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    answer = response.choices[0].message.content

    if req.sessionId not in sessions:
        sessions[req.sessionId] = []

    sessions[req.sessionId].append({
        "user": req.message,
        "bot": answer
    })

    return {
        "reply": answer,
        "retrievedChunks": len(results)
    }
