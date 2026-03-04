from fastapi import FastAPI
from pydantic import BaseModel
import chromadb
import os
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
import open_clip
from openai import OpenAI
import gc
import re
import html
from typing import Optional

app = FastAPI(title="NASA Space IR Backend - Multi-Engine RAG")

# --- 1. Configuration & Model Loading ---
CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = os.getenv("CHROMA_PORT", "8000")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama_service:11434/v1")

device = "cuda" if torch.cuda.is_available() else "cpu"

# BERT for text-based semantic search
bert_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

# CLIP for image-based visual search
clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
clip_tokenizer = open_clip.get_tokenizer('ViT-B-32')
clip_model.to(device)

llm_client = OpenAI(base_url=OLLAMA_URL, api_key="ollama", timeout=120.0)

client = chromadb.HttpClient(host=CHROMA_HOST, port=int(CHROMA_PORT))
text_col = client.get_collection(name="nasa_text_search")
image_col = client.get_collection(name="nasa_image_search")

class SearchQuery(BaseModel):
    query: str
    top_k: int = 3
    # New parameter to decide which engine to use for RAG
    # mode can be "text" or "image"
    mode: Optional[str] = "text" 

# --- 2. Utility Functions ---

def clean_text(raw_text: str) -> str:
    """Removes HTML tags and cleans up text for LLM."""
    if not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?\-]', '', text)
    return re.sub(r'\s+', ' ', text).strip()

# --- 3. Endpoints ---

@app.post("/search/text")
async def text_search(payload: SearchQuery):
    emb = bert_model.encode(payload.query).tolist()
    return text_col.query(query_embeddings=[emb], n_results=payload.top_k)

@app.post("/search/image")
async def image_search(payload: SearchQuery):
    text_token = clip_tokenizer([payload.query]).to(device)
    with torch.no_grad():
        f = clip_model.encode_text(text_token)
        f = F.normalize(f, p=2, dim=-1)
        emb = f.cpu().numpy().flatten().tolist()
    return image_col.query(query_embeddings=[emb], n_results=payload.top_k)

@app.post("/search/rag")
async def rag_search(payload: SearchQuery):
    """
    Dynamic RAG: Retrieves Top-3 based on the selected search mode 
    (BERT for scientific context or CLIP for visual features).
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # Step 1: Execute retrieval based on the mode
    if payload.mode == "image":
        # CLIP Retrieval
        text_token = clip_tokenizer([payload.query]).to(device)
        with torch.no_grad():
            f = clip_model.encode_text(text_token)
            f = F.normalize(f, p=2, dim=-1)
            emb = f.cpu().numpy().flatten().tolist()
        results = image_col.query(query_embeddings=[emb], n_results=3)
    else:
        # BERT Retrieval (Default)
        with torch.no_grad():
            emb = bert_model.encode(payload.query).tolist()
        results = text_col.query(query_embeddings=[emb], n_results=3)
    
    ids = results['ids'][0]
    metas = results['metadatas'][0]

    if not metas:
        return {"ai_overview": "No data found.", "hybrid_results": {"metadatas": [[]], "ids": [[]]}}

    # Step 2: Build Context
    context_list = []
    for m in metas:
        c_title = clean_text(m.get('title', 'Unknown'))
        c_desc = clean_text(m.get('desc', ''))[:150]
        context_list.append(f"- {c_title}: {c_desc}")
    
    context_text = "\n".join(context_list)
    
    # Step 3: AI Summary
    try:
        # We tell the AI whether it's looking at visual or scientific matches
        engine_type = "visual characteristics" if payload.mode == "image" else "scientific metadata"
        
        response = llm_client.chat.completions.create(
            model="llama3",
            messages=[
                {
                    "role": "system", 
                    "content": "You are a NASA scientist. English only. 2 sentences max."
                },
                {
                    "role": "user", 
                    "content": f"Summarize the {engine_type} for '{payload.query}' using these top results:\n{context_text}"
                }
            ],
            temperature=0.1
        )
        summary = response.choices[0].message.content
    except Exception as e:
        summary = "AI Summary generation failed or timed out."

    return {
        "ai_overview": summary,
        "hybrid_results": {"metadatas": [metas], "ids": [ids]}
    }