#Without RAG


import streamlit as st
import requests
import pandas as pd
import pdfplumber
import os
import json
from docx import Document
import base64
import re

# Ollama API URL
OLLAMA_URL = "http://localhost:11434/api/generate"

# Initialize session state for chat history & extracted text
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "extracted_text" not in st.session_state:
    st.session_state.extracted_text = ""
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None

# Function to encode an image to base64
def encode_image_to_base64(image_path):
    """Converts an image file to a base64-encoded string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

# Function to extract text from different file types
def extract_text_from_pdf(pdf_file):
    """Extracts text from a PDF file using pdfplumber."""
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    return text.strip() if text else "No text extracted from PDF."

def extract_text_from_csv(csv_file):
    """Reads CSV file into a pandas DataFrame."""
    return pd.read_csv(csv_file)

def extract_text_from_xlsx(xlsx_file):
    """Reads Excel file into a pandas DataFrame."""
    return pd.read_excel(xlsx_file)

def extract_text_from_txt(txt_file):
    """Reads text file content."""
    return txt_file.read().decode("utf-8") if txt_file else "No text extracted from TXT."

def extract_text_from_docx(docx_file):
    """Extracts text from a DOCX file."""
    doc = Document(docx_file)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text if text else "No text extracted from DOCX."

def extract_text_from_image(image_file):
    """Extracts English text from an image using Ollama API, handling both structured (table) and unstructured (paragraph) data."""
    
    # Save uploaded file temporarily
    temp_image_path = "temp_image.jpg"
    with open(temp_image_path, "wb") as f:
        f.write(image_file.getbuffer())

    # Convert image to Base64
    base64_image = encode_image_to_base64(temp_image_path)

    # Updated prompt to enforce English-only extraction
    data = {
        "model": "chevalblanc/gpt-4o-mini:latest",
        "prompt": """Extract all readable text from this image **only in English**. 
                     - If the image contains a table, extract it in a structured tabular format (rows & columns).
                     - If the image has paragraphs, extract them as normal English text.
                     - Ignore non-English characters or provide their English translation where possible.
                     - Preserve bullet points, lists, and formatting where applicable.""",
        "images": [base64_image],
        "stream": False,
    }

    headers = {"Content-Type": "application/json"}
    response = requests.post(OLLAMA_URL, json=data, headers=headers)

    if response.status_code == 200:
        return response.json().get("response", "No text extracted.")
    return f"Error: {response.status_code} - {response.text}"

def parse_table(text):
    """Parses structured tabular data from text output."""
    lines = text.split("\n")
    headers = re.split(r"\s{2,}|\t", lines[0])  # Split by multiple spaces or tabs
    data = []
    for line in lines[1:]:
        if line.strip():
            row = re.split(r"\s{2,}|\t", line)
            data.append(row)
    return pd.DataFrame(data, columns=headers)

def process_uploaded_file(uploaded_file):
    """Determines file type and extracts text accordingly."""
    file_extension = os.path.splitext(uploaded_file.name)[-1].lower()

    if file_extension == ".pdf":
        return extract_text_from_pdf(uploaded_file)
    elif file_extension == ".csv":
        return extract_text_from_csv(uploaded_file)
    elif file_extension in [".xls", ".xlsx"]:
        return extract_text_from_xlsx(uploaded_file)
    elif file_extension == ".txt":
        return extract_text_from_txt(uploaded_file)
    elif file_extension == ".docx":
        return extract_text_from_docx(uploaded_file)
    elif file_extension in [".jpg", ".jpeg"]:
        return extract_text_from_image(uploaded_file)
    return "Unsupported file type."

# Strict system message to enforce direct responses
system_message = """You are a professional assistant. Follow these rules strictly:
- **Do not explain your thought process. Do not describe how you are analyzing the input. Just answer.**
- If asked for a summary, **directly provide** 5 bullet points.
- If asked for analysis, **directly provide** 5 key insights.
- If the question requires an answer from the context, **answer immediately without introductory phrases**.
- Use **concise** sentences with **no filler or unnecessary transitions**.
- **Never** state what you are about to do. **Just do it.**
- If the answer is not in the provided context, **say "I don't know"** without making assumptions.
- Always follow a **bullet point format** if summarizing or analyzing data."""

# Function to query Ollama
def query_ollama(model, prompt):
    """Queries Ollama API and streams the response content."""
    data = {"model": model, "prompt": prompt, "stream": True}
    headers = {"Content-Type": "application/json"}
    response = requests.post(OLLAMA_URL, json=data, headers=headers, stream=True)

    if response.status_code == 200:
        for chunk in response.iter_lines():
            if chunk:
                decoded_chunk = chunk.decode("utf-8")
                try:
                    chunk_json = json.loads(decoded_chunk)
                    if "response" in chunk_json:
                        yield chunk_json["response"]
                except json.JSONDecodeError:
                    yield "Error: Invalid JSON response."
    else:
        yield f"Error: {response.status_code}"

# UI Layout
st.set_page_config(page_title="📄 Ollama Chat Assistant", layout="wide")

# Sidebar
with st.sidebar:
    st.title("📂 File Upload")
    uploaded_file = st.file_uploader("Upload a file (CSV, XLSX, PDF, TXT, DOCX, JPG)", 
                                     type=["csv", "xlsx", "pdf", "txt", "docx", "jpg", "jpeg"])

    if uploaded_file:
        st.session_state.uploaded_file = uploaded_file
        st.session_state.extracted_text = process_uploaded_file(uploaded_file)

    st.subheader("📜 Extracted Text")
    if isinstance(st.session_state.extracted_text, pd.DataFrame):
        st.dataframe(st.session_state.extracted_text)
    else:
        st.text_area("Extracted Content", st.session_state.extracted_text, height=250, disabled=False)

    st.subheader("🗂 Chat History")
    for question, answer in st.session_state.chat_history:
        st.markdown(f"**🟢 🙋🏻‍♂️✨:** {question}")
        st.markdown(f"**🔵 🤖✨:** {answer}")
st.image('Zebra_Logo_K-300x120.jpg')
st.markdown(
    """
    <style>
    .title {
        font-size: 50px;
        color: #ffffff;
        font-family: 'Helvetica', sans-serif;
        text-align: center;
        font-weight: bold;
        background: -webkit-linear-gradient(left, #8e44ad, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
        margin: 20px 0;
        padding: 10px;
    }
    </style>
    <h1 class="title">POC - Ollama Chat Assistant</h1>
    """,
    unsafe_allow_html=True
)
# Main Chat Area

# st.title("💬 Chat with Your Document")
st.markdown(
    """
    <style>
    .custom-title {
        font-size: 36px;  /* Optimized size */
        font-family: 'Arial', sans-serif;
        text-align: left;
        font-weight: bold;
        padding: 5px 0;
        color: #222222;  /* Very Dark Grey */
    }
    .emoji {
        font-size: 32px;  /* Adjusted size */
        vertical-align: middle;
        margin-right: 8px;
    }
    .title-container {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    </style>
    <div class="title-container">
        <span class="emoji">🔎📄</span> 
        <h3 class="custom-title">Chat with Your Document</h3>
    </div>
    """,
    unsafe_allow_html=True
)

# User input
user_input = st.text_input("Ask a question:")

if st.button("Send") and user_input:
    context = st.session_state.extracted_text[:2000] if not isinstance(st.session_state.extracted_text, pd.DataFrame) else st.session_state.extracted_text.to_string()

    final_prompt = f"System: {system_message}\nContext: {context}\nUser: {user_input}\nAssistant:"

    with st.spinner("Generating response..."):
        response_container = st.empty()
        full_response = ""

        for chunk in query_ollama("llama3.2:latest", final_prompt):
            full_response += chunk
            response_container.markdown(f"**🔵 🤖✨:** {full_response}")

        st.session_state.chat_history.append((user_input, full_response))



# With RAG

# import streamlit as st
# import requests
# import pandas as pd
# import pdfplumber
# import os
# import json
# from docx import Document
# import base64
# import re
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.vectorstores import FAISS
# from langchain.memory import ConversationBufferMemory
# from langchain.chains import ConversationalRetrievalChain
# from langchain.prompts import PromptTemplate
# from langchain.llms import Ollama
# from langchain.embeddings.base import Embeddings

# # Ollama API URL
# OLLAMA_URL = "http://localhost:11434/api/generate"
# EMBEDDING_URL = "http://localhost:11434/api/embeddings"

# # Custom Embedding Class for Ollama
# class OllamaEmbeddings(Embeddings):
#     def __init__(self, model_name: str, api_url: str):
#         self.model_name = model_name
#         self.api_url = api_url

#     def embed_documents(self, texts: list[str]) -> list[list[float]]:
#         embeddings = []
#         for text in texts:
#             response = requests.post(
#                 self.api_url,
#                 json={"model": self.model_name, "prompt": text},
#                 headers={"Content-Type": "application/json"}
#             )
#             if response.status_code == 200:
#                 embeddings.append(response.json().get("embedding"))
#             else:
#                 raise ValueError(f"Error generating embedding: {response.text}")
#         return embeddings

#     def embed_query(self, text: str) -> list[float]:
#         response = requests.post(
#             self.api_url,
#             json={"model": self.model_name, "prompt": text},
#             headers={"Content-Type": "application/json"}
#         )
#         if response.status_code == 200:
#             return response.json().get("embedding")
#         else:
#             raise ValueError(f"Error generating embedding: {response.text}")

# # Initialize session state
# if "chat_history" not in st.session_state:
#     st.session_state.chat_history = []
# if "extracted_text" not in st.session_state:
#     st.session_state.extracted_text = ""
# if "uploaded_file" not in st.session_state:
#     st.session_state.uploaded_file = None
# if "vector_store" not in st.session_state:
#     st.session_state.vector_store = None
# if "text_processed" not in st.session_state:
#     st.session_state.text_processed = False

# # Function to encode image to base64
# def encode_image_to_base64(image_path):
#     with open(image_path, "rb") as image_file:
#         return base64.b64encode(image_file.read()).decode("utf-8")

# # Function to extract text from different file types
# def extract_text_from_pdf(pdf_file):
#     text = ""
#     with pdfplumber.open(pdf_file) as pdf:
#         for page in pdf.pages:
#             extracted = page.extract_text()
#             if extracted:
#                 text += extracted + "\n"
#     return text.strip() if text else "No text extracted from PDF."

# def extract_text_from_csv(csv_file):
#     return pd.read_csv(csv_file)

# def extract_text_from_xlsx(xlsx_file):
#     return pd.read_excel(xlsx_file)

# def extract_text_from_txt(txt_file):
#     return txt_file.read().decode("utf-8") if txt_file else "No text extracted from TXT."

# def extract_text_from_docx(docx_file):
#     doc = Document(docx_file)
#     text = "\n".join([para.text for para in doc.paragraphs])
#     return text if text else "No text extracted from DOCX."

# def extract_text_from_image(image_file):
#     temp_image_path = "temp_image.jpg"
#     with open(temp_image_path, "wb") as f:
#         f.write(image_file.getbuffer())
#     base64_image = encode_image_to_base64(temp_image_path)
#     data = {"model": "chevalblanc/gpt-4o-mini:latest", "prompt": "Extract English text.", "images": [base64_image], "stream": False}
#     headers = {"Content-Type": "application/json"}
#     response = requests.post(OLLAMA_URL, json=data, headers=headers)
#     if response.status_code == 200:
#         return response.json().get("response", "No text extracted.")
#     return f"Error: {response.status_code} - {response.text}"

# def process_uploaded_file(uploaded_file):
#     file_extension = os.path.splitext(uploaded_file.name)[-1].lower()
#     if file_extension == ".pdf":
#         text = extract_text_from_pdf(uploaded_file)
#     elif file_extension == ".csv":
#         text = extract_text_from_csv(uploaded_file)
#     elif file_extension in [".xls", ".xlsx"]:
#         text = extract_text_from_xlsx(uploaded_file)
#     elif file_extension == ".txt":
#         text = extract_text_from_txt(uploaded_file)
#     elif file_extension == ".docx":
#         text = extract_text_from_docx(uploaded_file)
#     elif file_extension in [".jpg", ".jpeg"]:
#         text = extract_text_from_image(uploaded_file)
#     else:
#         return "Unsupported file type."
#     return text

# # Function to query Ollama with RAG
# def query_ollama(model, prompt, vector_store):
#     qa_chain = ConversationalRetrievalChain.from_llm(
#         llm=Ollama(model=model),
#         retriever=vector_store.as_retriever(),
#         memory=ConversationBufferMemory(memory_key="chat_history", return_messages=True),
#         chain_type="stuff"
#     )
#     response = qa_chain({"question": prompt})
#     return response["answer"]

# st.set_page_config(page_title="📄 Ollama Chat Assistant", layout="wide")

# with st.sidebar:
#     st.image('Zebra_Logo_K-300x120.jpg')
#     st.title("📂 File Upload")
#     uploaded_file = st.file_uploader("Upload a file", type=["csv", "xlsx", "pdf", "txt", "docx", "jpg", "jpeg"])
#     clear_context = st.checkbox("Clear previous context and start fresh")

# if uploaded_file:
#     st.session_state.uploaded_file = uploaded_file
#     st.session_state.extracted_text = process_uploaded_file(uploaded_file)
#     st.session_state.text_processed = False

#     with st.spinner("Processing uploaded file..."):
#         text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#         texts = text_splitter.split_text(st.session_state.extracted_text)
        
#         # Initialize the custom embedding model
#         embedding_model = OllamaEmbeddings(model_name="nomic-embed-text:latest", api_url=EMBEDDING_URL)
        
#         # Generate embeddings for the texts
#         embeddings = embedding_model.embed_documents(texts)
        
#         # Use FAISS.from_texts with texts and embeddings
#         if clear_context or st.session_state.vector_store is None:
#             st.session_state.vector_store = FAISS.from_texts(texts, embeddings)
#         else:
#             # Add metadata (optional)
#             metadatas = [{"source": "uploaded_file"}] * len(texts)  # Example metadata
#             st.session_state.vector_store.add_texts(texts=texts, embeddings=embeddings, metadatas=metadatas)
        
#         st.session_state.text_processed = True
#         st.success("File processed successfully. You can now ask questions.")

# st.subheader("📜 Extracted Text")
# if isinstance(st.session_state.extracted_text, pd.DataFrame):
#     st.dataframe(st.session_state.extracted_text)
# else:
#     st.text_area("Extracted Content", st.session_state.extracted_text, height=250, disabled=False)

# user_input = st.text_input("Ask a question:")
# if st.button("Send") and user_input:
#     if "vector_store" not in st.session_state or st.session_state.vector_store is None:
#         st.error("Please upload a file first.")
#     else:
#         with st.spinner("Generating response..."):
#             response_container = st.empty()
#             full_response = query_ollama("llama3.2:latest", user_input, st.session_state.vector_store)
#             response_container.markdown(f"**🔵 🤖✨:** {full_response}")
#             st.session_state.chat_history.append((user_input, full_response))


# st.subheader("🗂 Chat History")
# for question, answer in st.session_state.chat_history:
#     st.markdown(f"**🟢 🙋🏻‍♂️✨:** {question}")
#     st.markdown(f"**🔵 🤖✨:** {answer}")







