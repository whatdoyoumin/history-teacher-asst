# Super simple chunk exporter (no sorting)
from langchain_community.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

import os
from dotenv import load_dotenv

load_dotenv()
embeddings = OpenAIEmbeddings()
faiss = FAISS.load_local("faiss_index_infopedia", embeddings, allow_dangerous_deserialization=True)

with open("simple_chunks.txt", "w", encoding="utf-8") as f:
    for i, doc in enumerate(faiss.docstore._dict.values()):
        f.write(f"\n--- CHUNK {i+1} ---\n")
        f.write(f"Source: {doc.metadata.get('source')}\n") 
        f.write(f"Tokens: {doc.metadata.get('chunk_tokens', 'unknown')}\n")
        f.write(f"\n{doc.page_content}\n")
        f.write("-" * 50 + "\n")

print("Done!")