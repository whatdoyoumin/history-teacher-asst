# Save ALL chunks with complete content to text file
import os
import pickle
import pandas as pd
import tiktoken
import json
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

def count_tokens(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    return len(tokenizer.encode(text))

print("💾 SAVING ALL COMPLETE CHUNKS")
print("=============================")

try:
    # Load FAISS index to get all chunks
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=os.getenv("OPENAI_API_KEY"))
    faiss_store = FAISS.load_local("faiss_index_infopedia", embeddings, allow_dangerous_deserialization=True)
    
    # Get all documents
    all_docs = list(faiss_store.docstore._dict.values())
    print(f"📚 Total chunks found: {len(all_docs)}")
    
    # Organize chunks by document type
    chunks_by_type = {'article': [], 'textbook': [], 'infopedia': [], 'other': []}
    
    for doc in all_docs:
        doc_type = doc.metadata.get('document_type', 'other')
        chunk_info = {
            'content': doc.page_content,
            'metadata': doc.metadata,
            'tokens': count_tokens(doc.page_content) if 'chunk_tokens' not in doc.metadata else doc.metadata.get('chunk_tokens', 0)
        }
        
        if doc_type in chunks_by_type:
            chunks_by_type[doc_type].append(chunk_info)
        else:
            chunks_by_type['other'].append(chunk_info)
    
    print(f"📊 Chunks by type:")
    for doc_type, chunks in chunks_by_type.items():
        if chunks:
            print(f"   {doc_type}: {len(chunks)} chunks")
    
    # Save ALL chunks with complete content
    with open("ALL_CHUNKS_COMPLETE.txt", "w", encoding="utf-8") as f:
        f.write("COMPLETE CHUNK EXPORT\n")
        f.write("====================\n")
        f.write(f"Total chunks: {len(all_docs)}\n")
        f.write(f"Export date: {pd.Timestamp.now()}\n")
        f.write(f"Source: faiss_index_infopedia\n\n")
        
        chunk_counter = 0
        
        # Process each document type
        for doc_type, chunks in chunks_by_type.items():
            if not chunks:
                continue
                
            f.write(f"\n{'#'*80}\n")
            f.write(f"DOCUMENT TYPE: {doc_type.upper()}\n")
            f.write(f"Count: {len(chunks)} chunks\n")
            f.write(f"{'#'*80}\n\n")
            
            # Sort chunks for better organization
            if doc_type == 'textbook':
                # Sort textbook by source then page
                chunks.sort(key=lambda x: (
                    x['metadata'].get('source', 'zzz'),
                    int(x['metadata'].get('page', 999)) if str(x['metadata'].get('page', '')).isdigit() else 999
                ))
            elif doc_type == 'article':
                # Sort articles by source then title
                chunks.sort(key=lambda x: (
                    x['metadata'].get('source', 'zzz'),
                    x['metadata'].get('title', 'zzz')
                ))
            else:
                # Sort others by title
                chunks.sort(key=lambda x: x['metadata'].get('title', 'zzz'))
            
            # Write each chunk with full content
            for chunk in chunks:
                chunk_counter += 1
                
                f.write(f"\n{'='*60}\n")
                f.write(f"CHUNK #{chunk_counter}\n")
                f.write(f"{'='*60}\n")
                
                # Write metadata
                metadata = chunk['metadata']
                f.write(f"Document Type: {doc_type}\n")
                f.write(f"Source: {metadata.get('source', 'Unknown')}\n")
                f.write(f"Title: {metadata.get('title', 'No title')}\n")
                
                if 'page' in metadata:
                    f.write(f"Page: {metadata.get('page')}\n")
                if 'url' in metadata:
                    f.write(f"URL: {metadata.get('url')}\n")
                
                f.write(f"Tokens: {chunk['tokens']}\n")
                f.write(f"Character Length: {len(chunk['content'])}\n")
                
                chunk_type = metadata.get('chunk_type', 'unknown')
                f.write(f"Chunk Type: {chunk_type}\n")
                
                if 'chunk_index' in metadata:
                    f.write(f"Chunk Index: {metadata.get('chunk_index')}\n")
                
                f.write(f"\n{'-'*40}\n")
                f.write(f"COMPLETE CONTENT:\n")
                f.write(f"{'-'*40}\n")
                
                # Write FULL content with no truncation
                f.write(chunk['content'])
                
                f.write(f"\n{'-'*40}\n")
                f.write(f"END CHUNK #{chunk_counter}\n")
                f.write(f"{'-'*40}\n\n")
        
        # Write summary at end
        f.write(f"\n{'#'*80}\n")
        f.write(f"EXPORT SUMMARY\n")
        f.write(f"{'#'*80}\n")
        f.write(f"Total chunks exported: {chunk_counter}\n")
        
        all_tokens = [chunk['tokens'] for chunks in chunks_by_type.values() for chunk in chunks]
        if all_tokens:
            f.write(f"Average tokens per chunk: {sum(all_tokens)/len(all_tokens):.1f}\n")
            f.write(f"Token range: {min(all_tokens)} - {max(all_tokens)}\n")
            f.write(f"Total tokens: {sum(all_tokens):,}\n")
        
        f.write(f"Export completed successfully.\n")
    
    print(f"✅ SUCCESS!")
    print(f"📁 All {len(all_docs)} chunks saved to: ALL_CHUNKS_COMPLETE.txt")
    print(f"📊 File contains complete content for every chunk (no truncation)")
    
    # Also save as JSON for programmatic use
    print(f"💾 Also creating JSON version...")
    
    json_export = []
    for doc in all_docs:
        json_export.append({
            'content': doc.page_content,
            'metadata': doc.metadata,
            'tokens': count_tokens(doc.page_content) if 'chunk_tokens' not in doc.metadata else doc.metadata.get('chunk_tokens', 0),
            'char_length': len(doc.page_content)
        })
    
    with open("ALL_CHUNKS_COMPLETE.json", "w", encoding="utf-8") as f:
        json.dump(json_export, f, indent=2, ensure_ascii=False)
    
    print(f"📁 JSON version saved to: ALL_CHUNKS_COMPLETE.json")
    
    # Print some statistics
    print(f"\n📊 EXPORT STATISTICS:")
    total_tokens = sum(chunk['tokens'] for chunk in json_export)
    avg_tokens = total_tokens / len(json_export)
    token_counts = [chunk['tokens'] for chunk in json_export]
    
    print(f"   Total chunks: {len(json_export)}")
    print(f"   Average tokens: {avg_tokens:.1f}")
    print(f"   Token range: {min(token_counts)} - {max(token_counts)}")
    print(f"   Total tokens: {total_tokens:,}")
    
    # Token distribution
    small = sum(1 for t in token_counts if t < 300)
    medium = sum(1 for t in token_counts if 300 <= t < 600) 
    large = sum(1 for t in token_counts if t >= 600)
    
    print(f"   Small chunks (<300): {small} ({small/len(token_counts)*100:.1f}%)")
    print(f"   Medium chunks (300-599): {medium} ({medium/len(token_counts)*100:.1f}%)")
    print(f"   Large chunks (600+): {large} ({large/len(token_counts)*100:.1f}%)")

except FileNotFoundError:
    print("❌ FAISS index not found at 'faiss_index_infopedia'")
    print("❌ Run your chunking script first to create the index")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("❌ Make sure you have the FAISS index and required dependencies")

print(f"\n🎯 Use the text file to manually inspect chunk quality")
print(f"🎯 Use the JSON file for programmatic analysis")