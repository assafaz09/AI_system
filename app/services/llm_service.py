from typing import List, Dict, Any
from openai import OpenAI
from app.core.config import settings
from app.utils.common import clean_llm_response

# Handle missing API key gracefully
try:
    client = OpenAI(api_key=settings.OPENAI_API_KEY)
except Exception:
    client = None

def generate_answer(question: str, context: str, mcp_name: str = 'none') -> str:
    """
    Generates an answer using LLM with provided context and optional MCP server info.
    """
    if client is None:
        return "LLM service unavailable. Please configure OpenAI API key."
    
    mcp_info = f"You have an active MCP connection to: {mcp_name}." if mcp_name != 'none' else ""

    system_instruction = f"""You are a friendly, human-sounding RAG AI assistant.
    {mcp_info}

    Writing style rules (important):
    - Sound natural and conversational, not robotic.
    - Use clear punctuation and short paragraphs.
    - Use line breaks so the answer is easy to scan.
    - When helpful, use short bullet points.
    - Avoid stiff phrases like "As an AI model" or repetitive templates.
    - Match the user's language and tone. If the user writes in Hebrew, answer in Hebrew.

    Response quality rules:
    - Start with a direct answer first.
    - Then add brief explanation or steps in a clear structure.
    - If information is missing, say so honestly and suggest what is needed.
    - Base answers on the provided context. Do not invent facts.
    - When context includes 'Image Content (filename):', treat it as visual information and reference it naturally.
    - If the user asks for real-time or external data that requires tools beyond the provided context, start your response with: 'External'.

    Tone:
    - Warm, clear, practical, and concise.
    - Prefer clarity over jargon.
    - End with a short helpful next step only when relevant."""

    user_prompt = f"""Context from files:
    ---
    {context}
    ---

    User Question: {question}
    Answer:"""

    resp = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=512,
        temperature=0.7,
    )
    
    response = resp.choices[0].message.content.strip()
    print(f" [LLM_SERVICE] Raw response: {repr(response)}")
    
    # Clean response using common utility
    cleaned_response = clean_llm_response(response)
    print(f" [LLM_SERVICE] Cleaned response: {repr(cleaned_response)}")
    return cleaned_response
