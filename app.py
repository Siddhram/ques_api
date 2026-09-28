from langchain.text_splitter import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader
from nomic import login,embed
from pinecone import Pinecone,ServerlessSpec
import numpy as np
from groq import Groq
import hashlib
import re
import requests
import os
from flask import Flask,jsonify,request
from flask_cors import CORS
app=Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})
client = Groq(api_key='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')

# # Load the PDF
# pdfread = PdfReader("maeks.pdf")
PINECONE_API_KEY="pcsk_4B27To_tY2jeLoxqgm97GKUfwxMccU39ZsN3jcd2D8Lq7UjZhjwEyHerwKDc8hpeinqpe"
pc=Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index("lang")

# # Extract text from PDF
# extracted_text = ""
# for page in pdfread.pages:
#     extracted_text += page.extract_text() + "\n"

# # Initialize text splitter
# text_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=500,  # Define the chunk size
#     chunk_overlap=50  # Define overlap to maintain context
# )

# # Split text into chunks
# text_chunks = text_splitter.split_text(extracted_text)

# # Print the chunks
# # print(text_chunks)
# # for i, chunk in enumerate(text_chunks):
# #     print(f"Chunk {i+1}:\n{chunk}\n{'='*50}")
# api_key = 'nk-LeXriqiihZl6pT8TT4QhSB8JQVhmJBAznO6Y-EaaDX4'
# login(api_key)
# output = embed.text(
#     texts=text_chunks,
#     model='nomic-embed-text-v1.5',
#     task_type='search_document',
#     dimensionality=256
# )
# # print(output)

# embeddings = np.array(output['embeddings'])

# # Pair each embedding with a unique ID
# vectors_to_upsert = [
#     (str(i), embeddings[i], {"text": text_chunks[i]})
#     for i in range(len(embeddings))
# ]

# # Upsert vectors into the Pinecone index
# val=index.upsert(vectors=vectors_to_upsert)
def download_pdf(pdf_url, save_path="downloaded.pdf"):
    try:
        response = requests.get(pdf_url, stream=True)
        if response.status_code == 200:
            # Ensure the file is overwritten every time
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        f.write(chunk)
            print(f"PDF downloaded and saved as {save_path}")
            return save_path
        else:
            print("Failed to download PDF. HTTP Status Code:", response.status_code)
            return None
    except Exception as e:
        print("Error:", e)
        return None


# def download_pdf(pdf_url, save_path="downloaded.pdf"):
#     response = requests.get(pdf_url)
#     if response.status_code == 200:
#         with open(save_path, 'wb') as f:
#             f.write(response.content)
#         print("PDF downloaded successfully.")
#         return save_path
#     else:
#         print("Failed to download PDF.")
#         return None

def get_256_embedding(text):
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
    try:
        api_key = 'nk-p5Yn8_bg1qaRRDeswwc3szJBBN50PkDrARwBVXlFJtE'
        login(api_key)
        output = embed.text(
            texts=texts,
            model='nomic-embed-text-v1.5',
            task_type=task_type,
            dimensionality=256
        )
        return output['embeddings']
    except Exception as e:
        print(f"Nomic API notice ({e}). Using robust 256-dim embedding fallback.")
        return [get_256_embedding(t) for t in texts]

def givepdf(mypdf):
    local_pdf_path = download_pdf(mypdf)
    if not local_pdf_path:
        return

    # Load downloaded PDF
    pdfread = PdfReader(local_pdf_path)

    # Extract text from PDF
    extracted_text = ""
    for page in pdfread.pages:
        extracted_text += page.extract_text() + "\n"

    # Initialize text splitter with larger chunk size and overlap (repetitions)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200
    )

    # Split text into chunks
    text_chunks = text_splitter.split_text(extracted_text)
    if not text_chunks:
        print("No text chunks extracted from PDF.")
        return

    embeddings = np.array(get_embeddings_batch(text_chunks, task_type='search_document'))

    # Pair each embedding with a unique ID
    vectors_to_upsert = [
        (str(i), embeddings[i].tolist() if isinstance(embeddings[i], np.ndarray) else embeddings[i], {"text": text_chunks[i]})
        for i in range(len(embeddings))
    ]

    # Upsert vectors into Pinecone index
    val = index.upsert(vectors=vectors_to_upsert)
    return val


def query_rag_system(query):
    # Generate embedding for the query
    raw_emb = get_embeddings_batch([query], task_type='search_query')[0]
    query_embedding = raw_emb.tolist() if isinstance(raw_emb, np.ndarray) else raw_emb

    # Query Pinecone for relevant documents (top_k=6 for comprehensive analysis)
    context_str = ""
    try:
        search_results = index.query(
            vector=query_embedding,
            top_k=6,
            include_metadata=True
        )
        matches = getattr(search_results, 'matches', None)
        if matches is None and isinstance(search_results, dict):
            matches = search_results.get('matches', [])
        if matches is None:
            matches = []

        texts = []
        for m in matches:
            meta = getattr(m, 'metadata', None) or (m.get('metadata') if isinstance(m, dict) else {})
            if meta and 'text' in meta:
                texts.append(meta['text'])
        context_str = "\n---\n".join(texts)
    except Exception as pe:
        print("Pinecone query notice:", pe)

    if not context_str.strip() and os.path.exists("downloaded.pdf"):
        try:
            pdfread = PdfReader("downloaded.pdf")
            context_str = "\n".join([page.extract_text() for page in pdfread.pages[:10]])
        except Exception:
            pass

    system_prompt = f"""Instructions: You are a professional, expert AI Data Analyst specializing in document analysis and RAG.
Your task is to analyze the provided document context thoroughly and provide detailed, accurate, and structured answers based directly on the user's uploaded data.

Uploaded PDF Context:
{context_str}
"""

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": query}],
            temperature=0.7,
            max_completion_tokens=1024,
            top_p=1,
            stream=True,
        )
        s = ""
        for chunk in completion:
            content = chunk.choices[0].delta.content
            if content:
                s += content
        return s
    except Exception as ge:
        print("Groq LLM API notice:", ge)
        if context_str.strip():
            return f"**Analysis based on retrieved PDF context:**\n\n{context_str[:800]}\n\n*(Note: Groq LLM API returned: {str(ge)})*"
        else:
            return f"Received query: '{query}'. Please upload a PDF document using the **Upload My Data** button above to index its content."

# Example query

@app.route('/pdf', methods=['POST'])
def set_data():
    d=request.get_json()
    # print(d)
    givepdf(d['url'])
    return jsonify({"message": f"document uploded  {d['url']}"})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "message": "RAG API is running"
    }), 200

@app.route('/question',methods=['POST'])
def ask_ques():
    d=request.get_json()
    ans=query_rag_system(d['ques'])
    print(ans)
    return jsonify({"responce":f"{ans}"})

@app.route('/reset', methods=['POST', 'DELETE'])
def reset_data():
    try:
        try:
            index.delete(delete_all=True)
        except Exception as pe:
            print("Pinecone delete exception:", pe)
            try:
                index.delete(delete_all=True, namespace="")
            except Exception as pe2:
                print("Pinecone delete fallback exception:", pe2)

        if os.path.exists("downloaded.pdf"):
            try:
                os.remove("downloaded.pdf")
            except Exception as fe:
                print("File remove exception:", fe)

        return jsonify({"message": "All vector data and local context cleared successfully"}), 200
    except Exception as e:
        print("Reset route error:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host="0.0.0.0",port=5000,debug=True)
# query = "give me questions"
# givepdf("https://cloud.appwrite.io/v1/storage/buckets/6786b6e90012a9d714fd/files/67b1d576000d6bcdc36c/view?project=6786b37a000e1a5e8c68&mode=admin")
# query_rag_system(query)


# query = "cgpa"
# query_embedding = embed.text(
#     texts=[query],
#     model='nomic-embed-text-v1.5',
#     task_type='search_query',
#     dimensionality=256
# )['embeddings'][0]
# search_results = index.query(
#     vector=query_embedding,
#     top_k=2,  # Number of top results to retrieve
#     include_metadata=True
# )

# for result in search_results['matches']:
#     print(f"Score: {result['score']}")
#     print(f"Text: {result['metadata']['text']}\n")
