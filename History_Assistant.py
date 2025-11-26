import os
import streamlit as st
import boto3
from dotenv import load_dotenv
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnableLambda
from langchain.embeddings import OpenAIEmbeddings
from pydantic import BaseModel, ValidationError
import re
import pandas as pd
from util.llm_util import evaluate_sources, ANSWER_QUESTION_PROMPT, EVALUATE_SOURCES_PROMPT
from util.utility import check_user_credentials, get_custom_css_modifier
from tavily import TavilyClient
from langchain.schema import Document
import json
from datetime import datetime,timezone



# Load environment variables
if load_dotenv('.env'):
   #for local development
   OPENAI_API_KEY = os.getenv('GOVTEXT_API_KEY')
else:
   OPENAI_API_KEY = os.getenv('GOVTEXT_API_KEY')
if not OPENAI_API_KEY:
    st.error("GOVTEXT_API_KEY not found in secrets.")
    st.stop()

st.set_page_config(layout="wide")

def load_vectorstore():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=os.getenv("OPENAI_API_KEY"))
    s3_bucket_name = os.getenv("s3_bucket_name")
    
    if s3_bucket_name:
        local_path = "nhb_vectorstore"
        if not os.path.exists(f"{local_path}/index.faiss") or not os.path.exists(f"{local_path}/index.pkl"):
            s3 = boto3.resource("s3")
            os.makedirs(local_path, exist_ok=True)
            s3.Bucket(s3_bucket_name).download_file("index.faiss", f"{local_path}/index.faiss")
            s3.Bucket(s3_bucket_name).download_file("index.pkl", f"{local_path}/index.pkl")
        return FAISS.load_local(local_path, embeddings, allow_dangerous_deserialization=True)
    else:
        return FAISS.load_local("nhb_vectorstore", embeddings, allow_dangerous_deserialization=True)


class AnswerFormat(BaseModel):
    perspectives: list[str]
    discussion_questions: list[str]

def validate_answer_format(answer: str) -> bool:
    perspectives = re.findall(r"Perspective \d+: (.*?)\n", answer)
    discussion_questions = re.findall(r"\d+\. (.*?)\n", answer.split("Discussion Questions:")[1] if "Discussion Questions:" in answer else "")
    
    try:
        AnswerFormat(perspectives=perspectives, discussion_questions=discussion_questions)
        return True
    except ValidationError:
        return False



# Initialize S3 client
s3_client = boto3.client("s3")
s3_bucket_name = os.getenv("s3_bucket_name")  # Ensure this is set in your .env or environment variables

def log_to_s3(input_query, output_answer, context, similarity_threshold, feedback=None, bucket_name=s3_bucket_name, folder_name="query_log"):
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')

    # Serialize Document objects to dicts
    def serialize_doc(doc):
        return {
            "page_content": doc.page_content,
            "metadata": doc.metadata
        }

    serialized_context = [serialize_doc(doc) for doc in context] if context else []

    log_data = {
        "timestamp": timestamp,
        "input_query": input_query,
        "output_answer": output_answer,
        "context": serialized_context,
        "similarity_threshold": similarity_threshold,
        "feedback": feedback
    }

    folder_path = f"{folder_name}/"
    file_name = f"{folder_path}querylog_{timestamp.replace(' ', '_').replace(':', '-')}.json"

    try:
        s3_client.put_object(
            Bucket=bucket_name,
            Key=file_name,
            Body=json.dumps(log_data),
            ContentType='application/json'
        )
        print(f"Successfully logged to S3 at {file_name}")
    except Exception as e:
        print(f"Error logging to S3: {e}")


def filter_docs_by_source(docs, include_infopedia, include_textbooks, include_roots):
    """Filter retrieved documents based on selected sources, allowing partial matches and better debugging."""
    
    filtered_docs = []
    unmatched_sources = set()  # Track sources that don't match any filter

    for doc in docs:
        source = doc.metadata.get("source", "").lower().strip()  # Normalize case & remove whitespace

        if not source:
            unmatched_sources.add("(Missing Source)")
            continue  # Skip documents with no source metadata

        # Apply filter conditions with robust substring matching
        if (include_infopedia and "infopedia" in source) or \
           (include_textbooks and ("sec" in source or "textbook" in source)) or \
           (include_roots and ("roots" in source)):
            filtered_docs.append(doc)
        else:
            unmatched_sources.add(source)  # Track sources that didn’t match

    # Debugging: Show unmatched sources
    if not filtered_docs:
        st.warning(f"Warning: No sources matched your filters. Unmatched sources found: {', '.join(unmatched_sources)}")

    return filtered_docs



# Initialize Tavily Client
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def hybrid_search(vector_store, query, include_infopedia, include_textbooks, include_roots, faiss_top_k=10, tavily_top_k=3, similarity_threshold=0.2):
    """
    Combines vector retrieval from FAISS with real-time search from Tavily.
    Uses Tavily as a fallback if the FAISS results are not good enough.
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": faiss_top_k})
    
    # Retrieve documents and their similarity scores from FAISS
    ranked_results = vector_store.similarity_search_with_relevance_scores(query, k=faiss_top_k)

    # Filter FAISS results based on user-selected sources
    filtered_faiss_results = filter_docs_by_source([doc for doc, _ in ranked_results], include_infopedia, include_textbooks, include_roots)

    # Only consider docs that passed the filter and threshold
    relevant_docs = []
    for doc, score in ranked_results:
        if doc in filtered_faiss_results and score >= similarity_threshold:
            doc.metadata["similarity_score"] = score
            relevant_docs.append(doc)

    # If no FAISS results meet the threshold, use Tavily
    if not relevant_docs:
        tavily_response = tavily_client.search(query, search_depth="advanced")
        tavily_results = tavily_response.get("results", [])[:tavily_top_k]

        # Convert Tavily results into Document format
        tavily_docs = [
            Document(page_content=entry["content"], metadata={"source": entry["url"], "score": entry["score"]})
            for entry in tavily_results
        ]

        # Return Tavily results as the fallback
        return sorted(tavily_docs, key=lambda x: x.metadata.get("score", 1), reverse=True)

    # Return filtered and sorted FAISS results with similarity score
    return sorted(relevant_docs, key=lambda x: x.metadata.get("similarity_score", 1), reverse=True)



def answer_question_hybrid_search(vector_store, input_question, include_infopedia, include_textbooks, include_roots, similarity_threshold=0.2):
    retrieved_docs = hybrid_search(vector_store, input_question, include_infopedia, include_textbooks, include_roots, similarity_threshold=similarity_threshold)

    if not retrieved_docs:
        return {"answer": "No relevant sources found based on your filters.", "context": []}

    formatted_context = "\n\n".join(
        f"{' | '.join(f'{key}: {value}' for key, value in doc.metadata.items())}\n{doc.page_content[:500]}"
        for doc in retrieved_docs
    )

    rag_chain = (
        RunnableLambda(lambda x: {"context": x["context"], "question": x["question"]})
        | ANSWER_QUESTION_PROMPT
        | ChatOpenAI(model="gpt-4o", temperature=0, openai_api_base="https://llmaas.govtext.gov.sg/gateway", openai_api_key=os.getenv("GOVTEXT_API_KEY"))
    )

    result = rag_chain.invoke({"context": formatted_context, "question": input_question})
    log_to_s3(input_question, result.content, retrieved_docs, similarity_threshold)


    if not validate_answer_format(result.content):
        return {"answer": "Validation failed. Please try again.", "context": []}

    return {"answer": result.content, "context": retrieved_docs}

def render_ui():
    if not check_user_credentials():
        st.stop()
        # Show terms checkbox
    
    st.title("History Assistant (Beta)")
    st.write("Learn about the different perspectives of Singapore’s history through curated sources.")
    st.markdown(get_custom_css_modifier(), unsafe_allow_html=True)

        
    # Checkbox warning about AI hallucinations
    acknowledged = st.checkbox(
        "I acknowledge that content generation is performed using AI (Artificial Intelligence) and may result in inaccurate or hallucinated responses. "
        "Do conduct due diligence in validating the resource and content before use. [Learn more here.](./About)"
    )
    if not acknowledged:
        st.warning("⚠️ Please acknowledge the above statement before continuing.")
        st.stop()
    

    # Filter sources
    st.header("1. Select Resources")
    col1, col2, col3 = st.columns(3)  # Arrange filters in three columns for better layout

    with col1:
        include_infopedia = st.checkbox("Infopedia", value=True)
    with col2:
        include_textbooks = st.checkbox("Textbooks", value=True)
    with col3:
        include_roots = st.checkbox("Roots Articles", value=True)
    
    st.write("")


    st.header("2. Creativity Level")

    # Define the labels and corresponding backend values
    options = {
        "Low": 0,
        "Medium": 0.3,
        "High": 0.75 # more likely to use websearch
    }

    selected_label = st.radio(
        "Low creativity level will limit the bot's response to be more restrictive within the selected resources while higher creativity level would increase the bot's ability to refer to alternative resources in its response.",
        options=list(options.keys()),
        index=1,  # default to "Medium"
        horizontal=True
    )

    # Get the backend value from the selected label
    similarity_threshold = options[selected_label]
    
    st.header("3. Ask me something about Singapore's History 😊")


    user_input = st.text_area("Enter your question:", key="query_input")


    st.markdown(
    """
    <style>
    button[kind="secondary"] {
        font-size: 60px !important;
        height: 80px !important;
    }
    </style>
    """,
    unsafe_allow_html=True)


    # When the "Get Answer" button is clicked
    if st.button("Get Answer"):
        with st.spinner("Wait for it..."):
            if user_input:
                st.session_state.response = answer_question_hybrid_search(
                    st.session_state.vectorstore, user_input, include_infopedia, include_textbooks, include_roots, similarity_threshold
                )
            else:
                st.warning("Please enter a question.")


    # Display the answer and sources after retrieval
    if 'response' in st.session_state and st.session_state.response:
        st.subheader("Answer:")
        st.write(st.session_state.response['answer'])
        
        # Feedback with star rating
        st.subheader("Please help to rate this answer and provide feedback:")
        st.markdown('<span style="font-size:16px; font-weight:600;">Please help to rate this answer and provide feedback:</span>', unsafe_allow_html=True)
        feedback_rating = st.feedback(options="stars", key="feedback_stars")
        feedback_comment = st.text_area("Feedback Comments:", key="feedback_comment")
        submit_feedback = st.button("Submit Feedback - Please ensure that you input both a star rating and comment so that we can capture your response.")

        # Show the referenced sources in a table
        with st.expander("Referenced Sources"):
            if st.session_state.response['context']:
                sources_data = []
                

                for doc in st.session_state.response['context']:
                    source_info = {
                        "Title": doc.metadata.get("title", " "),
                        "Source": "Secondary 1 Textbook" if doc.metadata.get("source", "") == "Sec1" else "Secondary 2 Textbook" if doc.metadata.get("source", "") == "Sec2" else doc.metadata.get("source", "Unknown"),
                        "Page": doc.metadata.get("page", " "),
                        #"Page Content": doc.page_content[:300] + "...",
                        "URL": doc.metadata.get("url", " ")
                    }
                    sources_data.append(source_info)

                df_sources = pd.DataFrame(sources_data)
                df_sources.index = df_sources.index + 1
                st.table(df_sources)

                # Source evaluation (optional)
                st.subheader("Source Evaluation")
                evaluation = evaluate_sources(df_sources.reset_index(drop=False))
                st.write(evaluation)


                
        # Handle and log feedback if any rating is given
        #if feedback_rating is not None:
        if submit_feedback:
            sentiment_mapping = ["1", "2", "3", "4", "5"]
            selected_rating = int(sentiment_mapping[feedback_rating])  # Convert index to 1-5 rating

            st.success(f"Thank you! You rated this answer {selected_rating} star(s).")

            # Log feedback with S3 
            log_to_s3(
                input_query=user_input,
                output_answer=st.session_state.response['answer'],
                context=st.session_state.response['context'],
                similarity_threshold=similarity_threshold,
                feedback={
                    "star_rating": selected_rating,
                    "comment": feedback_comment
                }
            )

if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = load_vectorstore()

render_ui()
