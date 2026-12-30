# History Teaching Assistant with Langchain

A Retrieval-Augmented Generation (RAG) web application built with Streamlit that helps teachers prepare Singapore history lessons. Educators enter a topic or question (e.g., *"Who is the founder of Singapore?"*), and the app retrieves relevant passages from local historical archives and school textbooks—falling back to live web search when local similarity scores are low—to generate multiple historical perspectives and classroom discussion questions with citations.

## Project Structure
```
history-teacher-asst/
├── History_Assistant.py          # Main Streamlit UI, hybrid RAG pipeline, and S3 logging
├── generate_vectordb.py          # Offline script to embed corpora and build the FAISS index
├── nhb_vectorstore/              # Local FAISS index artifacts (index.faiss, index.pkl)
├── util/
│   ├── llm_util.py               # Prompt templates (ANSWER_QUESTION_PROMPT) & evaluate_sources()
│   └── utility.py                # Credential verification & custom CSS modifiers
├── data/
│   ├── roots_sg_articles_cleaned.csv
│   ├── infopedia.pickle
│   ├── textbooks.pkl
│   └── Data Exploration.ipynb    # Initial corpus cleaning and exploration
├── Database Exploration/
│   ├── VectorDB Creation.ipynb   # FAISS indexing experiments
│   └── vectordb_combined.ipynb   # Chroma & Pinecone evaluation notebooks
├── requirements.txt              # Python dependencies
└── .gitignore                    # Excludes .env, venv, and local cache files
```
## How a Query Works

When a user submits a question in the Streamlit UI (`History_Assistant.py`), the application executes a hybrid RAG pipeline:

1. **Authentication & Terms Gate:** Users log in via `check_user_credentials()` and acknowledge an AI accuracy disclaimer before accessing the query controls.
2. **Vector Store Initialization:** On session startup, `load_vectorstore()` initializes `OpenAIEmbeddings` (`text-embedding-3-small`) and loads the local FAISS index (`index.faiss` and `index.pkl`) from `nhb_vectorstore/` into memory. If `s3_bucket_name` is set, the index files are downloaded from AWS S3 first.
3. **User Controls & Threshold Mapping:**
   - **Resource Filters:** Teachers can toggle which corpora to include: **NLB Infopedia**, **Secondary 1 & 2 Textbooks**, and **Roots.sg Articles**.
   - **Creativity Level (Similarity Cutoff):** A radio selector maps UI labels directly to FAISS relevance score thresholds (`Low` → `0`, `Medium` → `0.3`, `High` → `0.75`). Higher thresholds make FAISS filtering stricter, increasing the likelihood of triggering the web search fallback.
4. **Hybrid Retrieval (`hybrid_search`):**
   - Queries FAISS for the top `k=10` documents with relevance scores (`similarity_search_with_relevance_scores`).
   - Filters results by the user's selected source checkboxes (`filter_docs_by_source`) and retains chunks meeting the `similarity_threshold`.
   - **Tavily Fallback:** If zero FAISS chunks pass both the source filter and similarity threshold, the app automatically falls back to **Tavily Search** (`search_depth="advanced"`, top `k=3` results) and converts those web results into LangChain `Document` objects.
5. **LLM Generation & Pydantic Validation (`answer_question_hybrid_search`):**
   - Formats the top retrieved chunks (metadata + first 500 characters per chunk) into `ANSWER_QUESTION_PROMPT`.
   - Invokes `gpt-4o` (`temperature=0`) via the **GovText LLM gateway** (`https://llmaas.govtext.gov.sg/gateway`).
   - Validates the output structure using regex + Pydantic (`AnswerFormat`) to ensure both `Perspective N:` blocks and `Discussion Questions:` are properly formatted.
6. **Citations, Evaluation & S3 Logging:**
   - Displays the generated perspectives and discussion questions alongside an expandable **Referenced Sources** table (Title, Source, Page, URL) and an automated `evaluate_sources()` summary.
   - Logs every query, retrieved context, threshold setting, and optional user star rating/comment (`st.feedback`) as JSON to AWS S3 (`query_log/`).

## Architecture & Stack

- **Frontend / App Server:** Streamlit (`History_Assistant.py`)
- **Orchestration & Validation:** LangChain (`RunnableLambda`, `PromptTemplate`), Pydantic
- **Vector Store & Embeddings:** FAISS (in-process) + OpenAI `text-embedding-3-small`
- **Web Search Fallback:** Tavily API (`TavilyClient`)
- **LLM Inference:** GPT-4o via GovText API Gateway
- **Storage, Logging & Hosting:** AWS S3 (index artifacts & JSON query/feedback logs) + **AWS ECS Fargate**

## Workflow
![workflow screenshot](img/image.png)

![workflow screenshot2](img/image2.png)



## Mermaid Diagram

```mermaid
flowchart TD
    subgraph Startup ["1. App Startup (load_vectorstore)"]
        S3[(AWS S3 Bucket)] -. "Downloads index.faiss & index.pkl\n(if not cached locally)" .-> LocalIdx[(nhb_vectorstore/\nLocal FAISS Index)]
        Emb["OpenAI Embeddings\n(text-embedding-3-small)"] --> LocalIdx
    end

    subgraph UI ["2. Streamlit UI (render_ui)"]
        User([Teacher / User]) --> Auth{"Credentials & AI\nDisclaimer Checked?"}
        Auth -- No --> Stop1([Stop])
        Auth -- Yes --> Inputs["Query + Source Filters\n(Infopedia / Textbooks / Roots)\n+ Creativity Level (0 / 0.3 / 0.75)"]
    end

    subgraph Retrieval ["3. Hybrid Search (hybrid_search)"]
        Inputs --> FaissSearch["FAISS Similarity Search\n(top k = 10)"]
        LocalIdx --> FaissSearch
        FaissSearch --> Filter["Filter by Selected Sources &\nSimilarity Threshold"]
        Filter --> CheckDocs{"Any chunks meet\nthreshold?"}
        CheckDocs -- Yes --> TopDocs["Ranked FAISS Chunks\n(metadata + page_content)"]
        CheckDocs -- No --> Tavily["Tavily Web Search Fallback\n(search_depth='advanced', top k = 3)"]
        Tavily --> TopDocs
    end

    subgraph Generation ["4. Generation, Validation & Logging"]
        TopDocs --> Prompt["Format Context (500 chars/chunk)\n+ ANSWER_QUESTION_PROMPT"]
        Prompt --> LLM["GovText API Gateway\n(GPT-4o, temperature=0)"]
        LLM --> LogS3["log_to_s3()\nSave query, context & threshold JSON"]
        LogS3 --> S3Log[(AWS S3\nquery_log/)]
        LLM --> Validate{"Pydantic Format Check\n(Perspectives + Discussion Qs)"}
        Validate -- Fail --> ErrMsg([Display Validation Error])
        Validate -- Pass --> Render["Render Answer, Referenced Sources Table,\nSource Evaluation & Star Feedback"]
        Render -. "Optional User Rating" .-> LogS3
    end