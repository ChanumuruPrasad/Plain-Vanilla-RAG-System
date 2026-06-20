import pandas as pd

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import *

print("Loading metadata...")

df = pd.read_csv(META_FILE)

texts = df["text"].fillna("").tolist()

metadatas = []

for _, row in df.iterrows():

    metadatas.append(
        {
            "chunk_id": str(row["chunk_id"]),
            "document": str(row["document"]),
            "section": str(row["section"])
        }
    )

print(f"Generating embeddings for {len(texts)} chunks...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_texts(
    texts=texts,
    embedding=embeddings,
    metadatas=metadatas
)

db.save_local("faiss_index")

print("FAISS index created successfully!")