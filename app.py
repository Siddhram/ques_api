import os
import re
import hashlib
import shutil
import requests
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from nomic import login, embed
from pinecone import Pinecone
from groq import Groq

try:
    import fitz  # PyMuPDF for robust PDF text extraction
except ImportError:
    fitz = None

# Initialize Flask App
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Configuration & Clients
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOWNLOADED_PDF_PATH = os.path.join(BASE_DIR, "downloaded.pdf")
EXTRACTED_TEXT_PATH = os.path.join(BASE_DIR, "extracted_text.txt")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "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")
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "pcsk_4B27To_tY2jeLoxqgm97GKUfwxMccU39ZsN3jcd2D8Lq7UjZhjwEyHerwKDc8hpeinqpe")
NOMIC_API_KEY = os.environ.get("NOMIC_API_KEY", "nk-p5Yn8_bg1qaRRDeswwc3szJBBN50PkDrARwBVXlFJtE")

client = Groq(api_key=GROQ_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index("lang")

# In-memory document cache
IN_MEMORY_FULL_TEXT = ""
IN_MEMORY_CHUNKS = []


def get_256_embedding(text):
    """Deterministic 256-dimension vector fallback."""
    dim = 256
    vec = np.zeros(dim, dtype=np.float32)
    words = re.findall(r'\w+', text.lower())
    if not words:
        return vec.tolist()

    tokens = list(words)
    for i in range(len(words) - 1):
        tokens.append(f"{words[i]}_{words[i+1]}")

    for token in tokens:
        h = int(hashlib.md5(token.encode('utf-8')).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) else -1.0
        vec[idx] += sign

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def get_embeddings_batch(texts, task_type='search_document'):
    """Compute 256-dim embeddings via Nomic or robust hash fallback."""
    try:
        login(NOMIC_API_KEY)
        output = embed.text(
            texts=texts,
            model='nomic-embed-text-v1.5',
            task_type=task_type,
            dimensionality=256
        )
        return output['embeddings']
    except Exception as e:
        print(f"Nomic API notice ({e}). Using deterministic 256-dim embedding fallback.")
        return [get_256_embedding(t) for t in texts]


def download_pdf(pdf_source, save_path=DOWNLOADED_PDF_PATH):
    """Download PDF from URL or copy from local filesystem."""
    try:
        # Check if source is already a local file path
        if os.path.exists(pdf_source):
            if os.path.abspath(pdf_source) != os.path.abspath(save_path):
                shutil.copyfile(pdf_source, save_path)
            print(f"Local PDF loaded from {pdf_source} into {save_path}")
            return save_path

        # If it references a local frontend upload folder
        if "/uploads/" in pdf_source:
            filename = pdf_source.split("/uploads/")[-1].split("?")[0]
            local_frontend_path = os.path.join(os.path.dirname(BASE_DIR), "frontend", "public", "uploads", filename)
            if os.path.exists(local_frontend_path):
                shutil.copyfile(local_frontend_path, save_path)
                print(f"Loaded directly from local frontend upload: {local_frontend_path}")
                return save_path

        # If it's a web/cloud URL
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
        }
        response = requests.get(pdf_source, headers=headers, stream=True, timeout=35)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=4096):
                    if chunk:
                        f.write(chunk)
            print(f"PDF downloaded successfully and saved as {save_path}")
            return save_path
        else:
            print(f"Failed to download PDF. HTTP Status Code: {response.status_code}")
            return None
    except Exception as e:
        print("Error downloading PDF:", e)
        return None


def extract_text_from_pdf(pdf_path):
    """
    Extract text using multi-engine strategy:
    1. PyMuPDF (fitz) - industry standard for modern PDFs
    2. pypdf / PyPDF2 - secondary fallback
    """
    extracted_text = ""

    # Strategy 1: PyMuPDF (fitz)
    if fitz is not None:
        try:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text") or ""
                if text.strip():
                    extracted_text += f"\n--- Page {page_num + 1} ---\n" + text.strip() + "\n"
            doc.close()
            if extracted_text.strip():
                print(f"PyMuPDF extracted {len(extracted_text)} characters.")
                return extracted_text.strip()
        except Exception as e:
            print("PyMuPDF (fitz) extraction notice:", e)

    # Strategy 2: PyPDF2 / pypdf
    try:
        reader = PdfReader(pdf_path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                extracted_text += f"\n--- Page {i + 1} ---\n" + text.strip() + "\n"
        if extracted_text.strip():
            print(f"PdfReader extracted {len(extracted_text)} characters.")
            return extracted_text.strip()
    except Exception as e:
        print("PdfReader extraction notice:", e)

    return extracted_text.strip()


def givepdf(mypdf):
    """Process PDF, extract text, chunk, and index into Pinecone + local storage."""
    global IN_MEMORY_FULL_TEXT, IN_MEMORY_CHUNKS

    local_pdf_path = download_pdf(mypdf, DOWNLOADED_PDF_PATH)
    if not local_pdf_path or not os.path.exists(local_pdf_path):
        return {"status": "error", "message": "Failed to download or locate PDF file."}

    # Extract text from PDF
    extracted_text = extract_text_from_pdf(local_pdf_path)
    if not extracted_text:
        print("Warning: No text could be extracted from PDF (it might be a scanned image).")
        return {"status": "warning", "message": "No text could be extracted from the PDF. It may be scanned or empty."}

    # Persist extracted text to disk
    try:
        with open(EXTRACTED_TEXT_PATH, "w", encoding="utf-8") as f:
            f.write(extracted_text)
    except Exception as fe:
        print("Error saving extracted text to file:", fe)

    IN_MEMORY_FULL_TEXT = extracted_text

    # Chunk text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    text_chunks = text_splitter.split_text(extracted_text)
    if not text_chunks:
        text_chunks = [extracted_text]

    IN_MEMORY_CHUNKS = text_chunks

    # Clear old vectors from Pinecone index
    try:
        index.delete(delete_all=True)
    except Exception:
        try:
            index.delete(delete_all=True, namespace="")
        except Exception:
            pass

    # Upsert vectors to Pinecone
    try:
        embeddings = np.array(get_embeddings_batch(text_chunks, task_type='search_document'))
        vectors_to_upsert = [
            (str(i), embeddings[i].tolist() if isinstance(embeddings[i], np.ndarray) else embeddings[i], {"text": text_chunks[i]})
            for i in range(len(embeddings))
        ]

        batch_size = 50
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            index.upsert(vectors=batch)
        print(f"Successfully indexed {len(vectors_to_upsert)} chunks to Pinecone.")
    except Exception as pe:
        print("Pinecone indexing notice:", pe)

    return {"status": "success", "chunks_count": len(text_chunks), "char_count": len(extracted_text)}


def get_available_document_text():
    """Retrieve available document text from memory, disk cache, or PDF."""
    global IN_MEMORY_FULL_TEXT

    if IN_MEMORY_FULL_TEXT and IN_MEMORY_FULL_TEXT.strip():
        return IN_MEMORY_FULL_TEXT.strip()

    if os.path.exists(EXTRACTED_TEXT_PATH):
        try:
            with open(EXTRACTED_TEXT_PATH, "r", encoding="utf-8") as f:
                content = f.read()
                if content.strip():
                    IN_MEMORY_FULL_TEXT = content.strip()
                    return IN_MEMORY_FULL_TEXT
        except Exception as e:
            print("Error reading extracted_text.txt:", e)

    if os.path.exists(DOWNLOADED_PDF_PATH):
        extracted = extract_text_from_pdf(DOWNLOADED_PDF_PATH)
        if extracted.strip():
            IN_MEMORY_FULL_TEXT = extracted.strip()
            try:
                with open(EXTRACTED_TEXT_PATH, "w", encoding="utf-8") as f:
                    f.write(IN_MEMORY_FULL_TEXT)
            except Exception:
                pass
            return IN_MEMORY_FULL_TEXT

    return ""


def retrieve_context_for_query(query):
    """
    Retrieve optimal context for the query:
    1. If full document is within Groq's large context window (<= 35,000 chars),
       provide the complete document text for 100% comprehensive answers.
    2. If document is larger, combine Pinecone semantic search + keyword matches.
    """
    doc_text = get_available_document_text()
    if not doc_text:
        return ""

    # If document fits comfortably in the LLM context window (<= 35k chars ~ 7-8k tokens)
    # Give the LLM the entire document for perfect accuracy and ChatGPT-like fluency
    if len(doc_text) <= 35000:
        return doc_text

    # For larger documents, perform hybrid search (Pinecone semantic search + keyword fallback)
    retrieved_chunks = []
    seen_chunks = set()

    # Step 1: Pinecone semantic retrieval
    try:
        raw_emb = get_embeddings_batch([query], task_type='search_query')[0]
        query_embedding = raw_emb.tolist() if isinstance(raw_emb, np.ndarray) else raw_emb

        search_results = index.query(
            vector=query_embedding,
            top_k=8,
            include_metadata=True
        )
        matches = getattr(search_results, 'matches', None)
        if matches is None and isinstance(search_results, dict):
            matches = search_results.get('matches', [])
        if matches:
            for m in matches:
                meta = getattr(m, 'metadata', None) or (m.get('metadata') if isinstance(m, dict) else {})
                if meta and 'text' in meta:
                    t = meta['text'].strip()
                    if t and t not in seen_chunks:
                        retrieved_chunks.append(t)
                        seen_chunks.add(t)
    except Exception as pe:
        print("Pinecone search notice:", pe)

    # Step 2: Keyword / BM25-like heuristic fallback over chunks if needed
    global IN_MEMORY_CHUNKS
    if not IN_MEMORY_CHUNKS and doc_text:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        IN_MEMORY_CHUNKS = text_splitter.split_text(doc_text)

    if IN_MEMORY_CHUNKS:
        query_words = set(re.findall(r'\w+', query.lower()))
        scored_chunks = []
        for chunk in IN_MEMORY_CHUNKS:
            chunk_lower = chunk.lower()
            score = sum(1 for word in query_words if word in chunk_lower)
            if score > 0:
                scored_chunks.append((score, chunk))
        scored_chunks.sort(key=lambda x: x[0], reverse=True)

        for _, chunk in scored_chunks[:5]:
            t = chunk.strip()
            if t and t not in seen_chunks:
                retrieved_chunks.append(t)
                seen_chunks.add(t)

    # If still empty, grab first 30,000 characters
    if not retrieved_chunks:
        return doc_text[:30000]

    return "\n\n---\n\n".join(retrieved_chunks[:10])


GROQ_MODELS_PRIORITY = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def call_groq_chat(messages, temperature=0.3, max_tokens=1500):
    """Attempt completion with prioritized models from your Groq console."""
    last_error = None
    for model_name in GROQ_MODELS_PRIORITY:
        try:
            # Try with max_completion_tokens
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
                stream=False,
            )
            return completion.choices[0].message.content
        except Exception as e1:
            err1 = str(e1)
            print(f"Model '{model_name}' attempt with max_completion_tokens notice: {err1}")
            try:
                # Fallback to max_tokens or default params
                completion = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    max_tokens=max_tokens,
                    stream=False,
                )
                return completion.choices[0].message.content
            except Exception as e2:
                err2 = str(e2)
                print(f"Model '{model_name}' attempt with max_tokens notice: {err2}")
                try:
                    # Minimal params fallback
                    completion = client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        stream=False,
                    )
                    return completion.choices[0].message.content
                except Exception as e3:
                    last_error = e3
                    print(f"Model '{model_name}' failed completely: {e3}")
                    continue

    if last_error:
        raise last_error
    raise RuntimeError("No Groq models could be reached.")


def query_rag_system(query):
    """
    Query the document-based RAG system.
    - Answers like ChatGPT: conversational, well-formatted, intelligent, and helpful.
    - Answers ONLY using facts from the uploaded document.
    - If the document does not have the answer, politely states so without hallucinating.
    """
    context_str = retrieve_context_for_query(query)

    if not context_str.strip():
        return (
            "I don't have access to any uploaded document yet. "
            "Please upload your PDF document first using the **Upload** button, "
            "and I will gladly answer your questions based strictly on its content!"
        )

    # Conversational ChatGPT-style system prompt strictly grounded in document facts
    system_prompt = f"""You are a helpful, intelligent AI assistant (like ChatGPT) answering questions about the user's uploaded document.

CORE GUIDELINES:
1. Grounded Accuracy: Answer the user's question using ONLY the facts and information directly provided in the "Uploaded Document Context" below. Do not assume, speculate, or bring in outside world knowledge.
2. ChatGPT-like Quality:
   - Provide clear, natural, well-explained, and conversational responses.
   - Use clean Markdown formatting: headings, bullet points, bold key terms, or tables where appropriate to make information easy to read.
   - Do NOT give robotic or dry one-liners. Present the answer cleanly, articulately, and professionally.
3. Information Not in Document:
   - If the answer to the asked question is NOT present or cannot be determined from the provided document context, DO NOT invent an answer or hallucinate details.
   - Instead, state politely and clearly that the uploaded document does not contain this information (e.g., "Based on the uploaded document, I could not find information regarding [topic]. The document does not mention details about this.").
4. Conversational Courtesy:
   - If the user sends a greeting (e.g., "hi", "hello"), reply warmly and invite them to ask questions about the uploaded document.
   - If the user asks for a summary, overview, or key points, provide a comprehensive, structured breakdown based on the document context.

Uploaded Document Context:
{context_str}
"""

    try:
        return call_groq_chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.3,
            max_tokens=1500
        )
    except Exception as ge:
        print("Groq LLM API notice:", ge)
        # Fallback in case of Groq network / quota error
        return (
            f"I encountered a temporary issue communicating with the language model: {str(ge)}.\n\n"
            f"Here is a snippet of relevant content from your document:\n\n"
            f"```\n{context_str[:800]}\n```"
        )


# API Endpoints
@app.route('/pdf', methods=['POST'])
def set_data():
    try:
        # 1. Direct file upload
        if 'file' in request.files:
            file = request.files['file']
            if file.filename != '':
                file_path = DOWNLOADED_PDF_PATH
                file.save(file_path)
                result = givepdf(file_path)
                return jsonify({
                    "status": "success",
                    "message": f"Document '{file.filename}' uploaded and indexed successfully.",
                    "details": result
                }), 200

        # 2. JSON payload with URL or path
        d = request.get_json(silent=True) or {}
        pdf_target = d.get('url') or d.get('pdf_url') or d.get('path')
        if not pdf_target:
            return jsonify({"status": "error", "message": "No 'url' or file provided in request."}), 400

        result = givepdf(pdf_target)
        return jsonify({
            "status": "success",
            "message": f"Document indexed successfully from {pdf_target}",
            "details": result
        }), 200
    except Exception as e:
        print("Error in /pdf route:", e)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "message": "RAG API is running"
    }), 200


@app.route('/question', methods=['POST'])
def ask_ques():
    try:
        d = request.get_json(silent=True) or {}
        query = d.get('ques') or d.get('query') or d.get('question')
        if not query:
            return jsonify({"error": "No question provided in request body."}), 400

        ans = query_rag_system(query)
        print(f"Query: {query}\nResponse: {ans[:100]}...")
        # Return both keys for 100% frontend compatibility
        return jsonify({
            "response": ans,
            "responce": ans
        }), 200
    except Exception as e:
        print("Error in /question route:", e)
        return jsonify({"error": str(e)}), 500


@app.route('/reset', methods=['POST', 'DELETE'])
def reset_data():
    global IN_MEMORY_FULL_TEXT, IN_MEMORY_CHUNKS
    try:
        # Clear Pinecone index
        try:
            index.delete(delete_all=True)
        except Exception as pe:
            print("Pinecone delete notice:", pe)
            try:
                index.delete(delete_all=True, namespace="")
            except Exception:
                pass

        # Clear local saved PDF and extracted text
        if os.path.exists(DOWNLOADED_PDF_PATH):
            try:
                os.remove(DOWNLOADED_PDF_PATH)
            except Exception as fe:
                print("PDF remove notice:", fe)

        if os.path.exists(EXTRACTED_TEXT_PATH):
            try:
                os.remove(EXTRACTED_TEXT_PATH)
            except Exception as fe:
                print("Text remove notice:", fe)

        IN_MEMORY_FULL_TEXT = ""
        IN_MEMORY_CHUNKS = []

        return jsonify({"message": "All vector data and local context cleared successfully"}), 200
    except Exception as e:
        print("Reset route error:", e)
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
