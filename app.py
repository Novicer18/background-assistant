import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# --- CONFIG ---
st.set_page_config(page_title="About Me: AI Assistant", layout="centered")
st.title("👨‍💻 Ask anything about Sirajudin Seid")

GROQ_API_KEY = st.secrets["GROQ_API_KEY"] # Secure way to handle keys in production

@st.cache_resource
def initialize_knowledge_base():
    llm = ChatGroq(api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # LOAD YOUR BIO AUTOMATICALLY
    if os.path.exists("my_bio.pdf"):
        loader = PyPDFLoader("my_bio.pdf")
        pages = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        chunks = splitter.split_documents(pages)
        vector_db = FAISS.from_documents(chunks, embeddings)
        return llm, vector_db
    else:
        st.error("Bio file not found! Please ensure 'my_bio.pdf' is in the folder.")
        return llm, None

llm, vector_db = initialize_knowledge_base()

# --- CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hi! I'm Sirajudin Seid's AI assistant. Ask me about his experience, projects, or hobbies!"}]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).markdown(msg["content"])

if prompt := st.chat_input("Ask me something..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)

    with st.chat_message("assistant"):
        if vector_db:
            docs = vector_db.similarity_search(prompt, k=3)
            context = "\n\n".join([doc.page_content for doc in docs])
            
            # System instructions ensure it stays in character
            full_prompt = f"""You are the AI assistant for Sirajudin Seid. 
            Answer questions about him using only the following context:
            {context}
            
            Question: {prompt}"""
            
            response = llm.invoke(full_prompt).content
        else:
            response = "I'm currently missing my knowledge base. Please try again later."

        st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})