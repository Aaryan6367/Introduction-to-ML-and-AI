import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
from google import genai
from google.genai import types
import numpy as np
import os

# Set up page config
st.set_page_config(page_title="IITB Insti-Assist", page_icon="🎓", layout="wide")

# FIX: Safely looks for environment variable, otherwise falls back to the secure UI input box
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or st.sidebar.text_input("Enter Gemini API Key", type="password")

@st.cache_resource
def load_rag_core():
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return embed_model, text_splitter

embed_model, text_splitter = load_rag_core()

@st.cache_data
def build_vector_database():
    documents = [
        {
            "source": "IITB UG Rule Book Section 4.2",
            "text": "The performance of a student in a course is evaluated through continuous assessment. The minimum attendance requirement for appearing in the end-semester examination is 80%. A student with less than 80% attendance will be awarded an 'DX' grade, which means a fail due to lack of attendance."
        },
        {
            "source": "IITB Academic Diary Policy 2025-26",
            "text": "SPI (Semester Performance Index) is calculated as the weighted average of the grade points obtained in all courses registered in that semester. CPI (Cumulative Performance Index) is the weighted average of all courses completed across all semesters."
        },
        {
            "source": "IITB Academic Calendar & Extensions",
            "text": "The last date for course dropping is usually the end of the 6th week of the semester. Dropping a course within this period leaves no mention of the course on the final transcript. After this deadline, dropping is only allowed on strict medical grounds approved by the Dean of Academic Affairs."
        },
        {
            "source": "IITB UG Rule Book Section 7.1",
            "text": "A student can opt for a 'Branch Change' at the end of the first year (second semester). To be eligible, the student must have completed all prescribed credits in the first two semesters and must possess a CPI greater than or equal to 8.00 for general category students."
        },
        {
            "source": "IITB Academic Evaluation Guidelines",
            "text": "Re-examination or 're-exam' is a facility provided only to students who receive an 'FF' grade in a core course. Elective courses do not qualify for re-examinations; if an elective is failed, the student must either repeat the course or choose another elective."
        }
    ]
    
    chunks = []
    metadata = []
    
    for doc in documents:
        split_texts = text_splitter.split_text(doc["text"])
        for text in split_texts:
            chunks.append(text)
            metadata.append(doc["source"])
            
    embeddings = embed_model.encode(chunks, convert_to_numpy=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    return index, chunks, metadata

index, chunks, metadata = build_vector_database()

st.title("🎓 IITB Insti-Assist: Academic RAG Specialist")
st.markdown("---")

query = st.text_input("Ask a question about IITB academic rules (e.g., Attendance, Branch Change, Course Drops):")

if query:
    if not GEMINI_API_KEY:
        st.error("Please provide a Gemini API Key to run the generator layer. Enter it in the sidebar.")
    else:
        query_vector = embed_model.encode([query], convert_to_numpy=True)
        distances, indices = index.search(query_vector, k=2)
        
        context_str = ""
        sources_found = set()
        
        for idx in indices[0]:
            if idx != -1:
                context_str += f"\n- {chunks[idx]}"
                sources_found.add(metadata[idx])
                
        system_instruction = (
            "You are an AI Academic Assistant strictly mapped to IIT Bombay policies. "
            "Your main task is to answer user queries using ONLY the text chunks provided in the Context section below. "
            "If the answer cannot be confidently found within the context, do not make anything up. "
            "Instead, you MUST respond exactly with: 'I am sorry, but I do not know the answer to that based on my current knowledge base.' "
            "Do not answer queries unrelated to the context."
        )
        
        prompt = f"Context:\n{context_str}\n\nQuestion: {query}\n\nAnswer:"
        
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.0 
                )
            )
            
            st.subheader("🤖 Grounded Answer")
            st.write(response.text)
            
            if "do not know" not in response.text.lower() and sources_found:
                st.markdown("---")
                st.markdown("**Validated Source Citations:**")
                for src in sources_found:
                    st.success(f"📄 Retrieved from: {src}")
                    
        except Exception as e:
            st.error(f"API Error: {str(e)}")