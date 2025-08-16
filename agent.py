from groq import Groq

client = Groq(
    api_key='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',
)

from rag_system import process_query
from fastapi import HTTPException

# Simple rules for when to call FAISS or not
def should_query_faiss(query: str) -> bool:
    simple_queries = ["hello", "hi", "how are you", "thank you", "bye"]
    if any(query.lower() in simple_query for simple_query in simple_queries):
        return False  # Don't query FAISS for basic greetings or simple queries
    return True  # Query FAISS for other questions

# Agent function to handle the logic
def agent(query: str, index, chunks) -> str:
    if should_query_faiss(query):
        # If we decide to query FAISS, process the query
        relevant_chunks = process_query(index, query, chunks)
        context = "\n".join(relevant_chunks)
        return context  # Return relevant context to pass to the Llama model
    else:
        # If no need to query FAISS, return a different action (e.g., a greeting or simple response)
        return "I'm here to assist you! Please ask something related to the documents."


def get_llama_response_with_history(context, query, history=None):
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": f"Context: {context}\n\nQuestion: {query}\nAnswer:"})
    chat_completion = client.chat.completions.create(
        messages=messages,
        model="llama3-70b-8192",
        temperature=0.5,
        max_tokens=300,
        top_p=1,
    )
    return chat_completion.choices[0].message.content

def process_query_with_llama_groq(index, query, chunks, history=None):
    relevant_chunks = process_query(index, query, chunks)
    context = "\n".join(relevant_chunks)
    response = get_llama_response_with_history(context, query, history)
    return response
