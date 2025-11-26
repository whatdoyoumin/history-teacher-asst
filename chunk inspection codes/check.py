# FRESH FAISS script with LARGE chunks (~600 tokens)
import os
import pickle
import pandas as pd
import tiktoken
import json
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document
from dotenv import load_dotenv

load_dotenv()

def count_tokens(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    return len(tokenizer.encode(text))

def sanitize_metadata(metadata):
    return {k: (v if isinstance(v, (str, int, float, bool)) else "Unknown") for k, v in metadata.items()}

print("🚀 FRESH FAISS SCRIPT - LARGE CHUNKS")
print("=====================================")

# Load CSV articles
print("📚 Loading articles...")
df = pd.read_csv("data/roots_sg_articles_cleaned.csv")
df['text'] = df['text'].fillna('missing content').astype(str)

articles = []
for _, row in df.iterrows():
    articles.append(Document(
        page_content=row['text'],
        metadata=sanitize_metadata({
            'title': row['title'],
            'source': row['source'],
            'url': row['url'],
            'document_type': 'article'
        })
    ))

# Load PDFs
print("📖 Loading textbooks...")
with open('data/textbooks.pkl', 'rb') as f:
    pdf_documents = pickle.load(f)

for doc in pdf_documents:
    doc.metadata['document_type'] = 'textbook'
    doc.metadata = sanitize_metadata(doc.metadata)

# Load Infopedia
print("🌏 Loading infopedia...")
with open("data/infopedia.pickle", "rb") as f:
    infopedia_data = pickle.load(f)

infopedia_articles = []
for title, details in infopedia_data.items():
    infopedia_articles.append(Document(
        page_content=details["content"],
        metadata=sanitize_metadata({
            'title': title,
            'source': details.get('source', 'Infopedia'),
            'url': details.get('url', 'No URL'),
            'last_update_date': details.get('last_update_date', 'Unknown'),
            'document_type': 'infopedia'
        })
    ))

all_documents = articles + pdf_documents + infopedia_articles
print(f"📄 Total docs: {len(all_documents)}")

# CREATE LARGE CHUNKS - THIS IS THE KEY PART
print("✂️ Creating LARGE chunks (target 500-600 tokens)...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2800,    # LARGE chunks - ~700 tokens
    chunk_overlap=500,  # LARGE overlap - ~125 tokens
    separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
    length_function=len
)

chunks = []

for doc in all_documents:
    # Try to keep textbook pages whole if reasonable
    if doc.metadata.get('document_type') == 'textbook':
        page_tokens = count_tokens(doc.page_content)
        if page_tokens <= 800:  # Keep pages up to 800 tokens whole
            chunks.append({
                "text": doc.page_content,
                "metadata": {
                    **doc.metadata,
                    "chunk_tokens": page_tokens,
                    "chunk_type": "full_page"
                }
            })
            continue
    
    # Split everything else into large chunks
    doc_chunks = text_splitter.split_documents([doc])
    
    for i, chunk_doc in enumerate(doc_chunks):
        chunk_tokens = count_tokens(chunk_doc.page_content)
        chunks.append({
            "text": chunk_doc.page_content,
            "metadata": {
                **chunk_doc.metadata,
                "chunk_tokens": chunk_tokens,
                "chunk_type": "large_split",
                "chunk_index": i
            }
        })

# Statistics
total_tokens = sum(chunk["metadata"]["chunk_tokens"] for chunk in chunks)
avg_tokens = total_tokens / len(chunks)
token_counts = [chunk["metadata"]["chunk_tokens"] for chunk in chunks]

print(f"\n📊 LARGE CHUNK RESULTS:")
print(f"📊 Total chunks: {len(chunks)}")
print(f"📊 Average tokens: {avg_tokens:.1f}")
print(f"📊 Token range: {min(token_counts)} - {max(token_counts)}")
print(f"📊 Chunks 400+ tokens: {sum(1 for t in token_counts if t >= 400)} ({sum(1 for t in token_counts if t >= 400)/len(token_counts)*100:.1f}%)")
print(f"📊 Chunks 600+ tokens: {sum(1 for t in token_counts if t >= 600)} ({sum(1 for t in token_counts if t >= 600)/len(token_counts)*100:.1f}%)")

# Save full chunks for inspection
print("💾 Saving COMPLETE chunks...")

# Create inspection file with FULL content
with open("LARGE_chunks_inspection.txt", "w", encoding="utf-8") as f:
    f.write(f"LARGE CHUNK INSPECTION - NO TRUNCATION\n")
    f.write(f"======================================\n")
    f.write(f"Chunk size: 2800 chars (target 700 tokens)\n") 
    f.write(f"Chunk overlap: 500 chars (125 tokens)\n")
    f.write(f"Total chunks: {len(chunks)}\n")
    f.write(f"Average tokens: {avg_tokens:.1f}\n")
    f.write(f"Token range: {min(token_counts)} - {max(token_counts)}\n\n")
    
    # Show 10 random examples with FULL content
    import random
    sample_chunks = random.sample(chunks, min(10, len(chunks)))
    
    for i, chunk in enumerate(sample_chunks, 1):
        f.write(f"\n{'='*80}\n")
        f.write(f"SAMPLE CHUNK {i}\n")
        f.write(f"Source: {chunk['metadata'].get('source', 'Unknown')}\n")
        f.write(f"Title: {chunk['metadata'].get('title', 'No title')}\n") 
        f.write(f"Tokens: {chunk['metadata']['chunk_tokens']}\n")
        f.write(f"Type: {chunk['metadata'].get('chunk_type', 'unknown')}\n")
        f.write(f"Character length: {len(chunk['text'])}\n")
        f.write(f"{'='*80}\n")
        f.write(f"COMPLETE CONTENT:\n")
        f.write(chunk['text'])  # FULL CONTENT - NO TRUNCATION
        f.write(f"\n{'='*80}\n")

# Create FAISS
print("🔍 Creating FAISS...")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=os.getenv("OPENAI_API_KEY"))

faiss_index = FAISS.from_texts(
    [chunk["text"] for chunk in chunks],
    embeddings,
    metadatas=[chunk["metadata"] for chunk in chunks]
)

faiss_index.save_local("faiss_index_infopedia")

print(f"\n✅ SUCCESS! LARGE chunks created!")
print(f"📁 Check 'LARGE_chunks_inspection.txt' for FULL content")
print(f"📊 Expected average: {avg_tokens:.1f} tokens (should be 500-600+)")

# Test search
print(f"\n🧪 Testing search...")
results = faiss_index.similarity_search("Singapore history", k=3)
for i, result in enumerate(results, 1):
    tokens = result.metadata.get('chunk_tokens', 'Unknown')
    print(f"   Result {i}: {tokens} tokens")

print(f"\n🎯 If average is still under 400 tokens, something is wrong!")