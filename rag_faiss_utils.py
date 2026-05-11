import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def load_documents(folder_path):
    """Lee todos los archivos .txt de la carpeta dada."""
    docs = []
    if not os.path.exists(folder_path):
        return docs
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            filepath = os.path.join(folder_path, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                docs.append({"filename": filename, "text": f.read()})
    return docs

def chunk_text(text, chunk_size=500, overlap=50):
    """Trocea el texto en fragmentos (chunks) de longitud en caracteres."""
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        # Si no estamos en el final, intentamos no cortar en medio de una palabra
        if end < text_len:
            last_space = text.rfind(" ", start, end)
            if last_space != -1 and last_space > start:
                end = last_space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        # Asegurar que start siempre avance para evitar loops infinitos
        next_start = end - overlap
        if next_start <= start:
            start = end  # Forzamos avanzar al final del chunk actual
        else:
            start = next_start
            
    return chunks

def build_faiss_index(embeddings):
    """Construye un índice FAISS L2 a partir de una lista de vectores (numpy array)."""
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

def save_index_and_chunks(index, chunks_data, index_path, chunks_path):
    """Guarda el índice vectorial y la metadata en disco."""
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=4)

def load_index_and_chunks(index_path, chunks_path):
    """Carga un índice vectorial y su metadata desde disco."""
    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        return None, None
    index = faiss.read_index(index_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)
    return index, chunks_data

def search_top_k(query_embedding, index, k=3):
    """Busca en el índice los k vectores más cercanos. Devuelve similitudes (distancia L2) e índices."""
    query_vector = np.array([query_embedding]).astype("float32")
    distances, indices = index.search(query_vector, k)
    return distances[0], indices[0]
