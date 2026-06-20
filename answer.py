import os
import pickle
import pandas as pd
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv
from tqdm import tqdm
from config import *

# Load environment variables
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError("Set GOOGLE_API_KEY environment variable")

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")

print(f"Loading vector index from {INDEX_PATH}...")
with open(INDEX_PATH, "rb") as f:
    index_data = pickle.load(f)

embeddings_arr = index_data["embeddings"]
metadatas = index_data["metadata"]
texts = index_data["texts"]

print("Loading test questions...")
test_df = pd.read_csv(TEST_FILE)

predictions = []

print("Running Q&A system...")
for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
    qid = row["id"]
    question = row["question"]

    # 1. Embed the query
    try:
        query_resp = genai.embed_content(
            model=EMBED_MODEL,
            content=question,
            task_type="retrieval_query"
        )
        q_embed = np.array(query_resp['embedding'], dtype=np.float32)
    except Exception as e:
        print(f"Embedding query error for ID {qid}: {e}")
        predictions.append({
            "id": qid,
            "prediction": "Insufficient information in corpus.",
            "pred_source": "",
            "pred_section": ""
        })
        continue

    # 2. Similarity search using numpy (cosine similarity)
    # L2 normalize embeddings and query to ensure correct similarity
    norm_embeddings = embeddings_arr / np.linalg.norm(embeddings_arr, axis=1, keepdims=True)
    norm_q = q_embed / np.linalg.norm(q_embed)
    scores = np.dot(norm_embeddings, norm_q)
    
    top_k_idx = np.argsort(scores)[::-1][:TOP_K]

    # 3. Retrieve chunks and metadatas
    retrieved_texts = [texts[idx] for idx in top_k_idx]
    retrieved_meta = [metadatas[idx] for idx in top_k_idx]

    context_parts = []
    for idx, (txt, meta) in enumerate(zip(retrieved_texts, retrieved_meta)):
        doc_name = meta.get("document", "Unknown")
        sec_name = meta.get("section", "Unknown")
        context_parts.append(f"--- Document: {doc_name} | Section: {sec_name} ---\n{txt}")
    
    context = "\n\n".join(context_parts)

    prompt = f'''You are a Defence Procurement Policy assistant.
Your task is to answer the question using ONLY the provided document context below.

Instructions:
1. Base your answer strictly and exclusively on the facts provided in the Context.
2. Do not assume, extrapolate, or use outside knowledge.
3. If the answer cannot be directly and fully found in the Context, respond EXACTLY with:
Insufficient information in corpus.
4. Keep the answer factual, direct, and concise.

Context:
{context}

Question:
{question}

Return ONLY the answer without any prefixes, chat meta, or intro.
'''

    try:
        response = model.generate_content(prompt)
        answer = response.text.strip()
    except Exception as e:
        print(f"LLM generation error for ID {qid}: {e}")
        answer = "Insufficient information in corpus."

    # If answer is unavailable, clear source and section
    if "insufficient information in corpus" in answer.lower():
        answer = "Insufficient information in corpus."
        source = ""
        section = ""
    else:
        # Get source and section of the most relevant chunk
        source = retrieved_meta[0].get("document", "")
        section = retrieved_meta[0].get("section", "")

    predictions.append({
        "id": qid,
        "prediction": answer,
        "pred_source": source,
        "pred_section": section
    })

out = pd.DataFrame(predictions)
out.to_csv(OUTPUT_FILE, index=False)

print(f"Saved {OUTPUT_FILE}")
