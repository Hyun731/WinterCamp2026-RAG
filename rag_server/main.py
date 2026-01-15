from fastapi import FastAPI
import uvicorn
import chromadb
import tiktoken
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel
import requests
import uuid

embedding_model = SentenceTransformer('jhgan/ko-sroberta-multitask', device='cuda')


class MyEmbeddingFunction(chromadb.EmbeddingFunction):
    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        return embedding_model.encode(input).tolist()


chroma_client = chromadb.PersistentClient(path="./chroma_data")
collection_name = 'samsung_collection'
samsung_collection = chroma_client.get_or_create_collection(
    name=collection_name,
    embedding_function=MyEmbeddingFunction()
)

app = FastAPI()


def split_text(full_text, chunk_size, overlap=50):
    encoder = tiktoken.encoding_for_model("gpt-4o")
    tokens = encoder.encode(full_text)

    chunks = []
    for i in range(0, len(tokens), chunk_size - overlap):
        chunk_tokens = tokens[i: i + chunk_size]
        chunks.append(encoder.decode(chunk_tokens))
    return chunks

class UploadRequest(BaseModel):
    full_text: str
    chunk_size: int = 1024

@app.post("/upload")
def upload(data : UploadRequest):
    chunk_list = split_text(data.full_text, data.chunk_size,50)
    id_list = [str(uuid.uuid4()) for _ in range(len(chunk_list))]
    samsung_collection.add(documents=chunk_list, ids=id_list)
    return {"status": "ok", "chunks": len(chunk_list)}


@app.post("/answer")
def answer(query: str, results_num: int = 8):
    retrieved_doc = samsung_collection.query(query_texts=query, n_results=results_num)
    context_list = retrieved_doc['documents'][0]
    refer = "\n---\n".join(context_list)

    url = "http://host.docker.internal:11434/api/generate"

    payload = {
        "model": "gemma2:2b",
        "prompt": f'''System: You are a financial analysis specialist at Samsung Electronics Korea.
        
            Answer the user's question based on the information provided in the [Context].
        
            If you cannot find the exact figure in the [Context], do not force an answer; instead, answer "I cannot find it in the data."
        
            For tabular data, accurately compare rows and columns.
        
            [Context]: {refer}
        
            [Question]: {query}
        
            Answer in Korean:''',
        "stream": False
    }

    try:
        response = requests.post(url, json=payload, timeout=60)
        return response.json()
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7777)