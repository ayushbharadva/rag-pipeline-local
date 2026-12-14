import os
from dotenv import load_dotenv
from openai import OpenAI
from main import collection

load_dotenv()

# The number of results the retrieval phase should return
N_RESULTS = 2
SYSTEM_PROMPT = "Answer only using the context. If the answer isn't in the context, say you don't know."


llm_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",   # this sends requests to Groq instead of OpenAI
)
LLM_MODEL = "openai/gpt-oss-20b"   # one of Groq's models; see the Models page in the Groq console


def generate(question, chunks):
    context = "\n".join(chunks)
    response = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role":"system", "content":SYSTEM_PROMPT},
            {"role":"user", "content":f"Context:\n{context}\n\nQuestion\n{question}\n"}
        ]
    )
    return response.choices[0].message.content


def retrieve(question):
    """query ChromaDB to find the most semantically similar chunks."""

    results = collection.query(
        query_texts=[question],
        n_results=N_RESULTS
    )

    documents = results["documents"]
    if documents is None:
        return []
    return documents[0]


if __name__ == "__main__":
    question = "Can I return an opened item?"
    chunks = retrieve(question)
    print(generate(question, chunks))