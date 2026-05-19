import os
from sentence_transformers import SentenceTransformer
from rag_faiss_utils import load_index_and_chunks, search_top_k

INDEX_DIR = "index"

# Caché
embedder_cache = {}
index_cache = {}
chunks_cache = {}

def get_model_and_index(model_key, model_name):
    if model_key not in embedder_cache:
        print(f"Cargando modelo {model_name}...")
        embedder_cache[model_key] = SentenceTransformer(model_name)
        
        index_path = os.path.join(INDEX_DIR, f"{model_key}_faiss.index")
        chunks_path = os.path.join(INDEX_DIR, f"{model_key}_chunks.json")
        
        # Retrocompatibilidad con la ubicación original
        index_path = os.path.abspath(index_path)
        chunks_path = os.path.abspath(chunks_path)
        
        index, chunks = load_index_and_chunks(index_path, chunks_path)
        if index is None:
            raise Exception(f"Índice para {model_key} no encontrado. Por favor, ejecuta build_index.py primero.")
            
        index_cache[model_key] = index
        chunks_cache[model_key] = chunks
        
    return embedder_cache[model_key], index_cache[model_key], chunks_cache[model_key]

def retrieve_context(pregunta, model_key, model_name, top_k):
    embedder, index, chunks_data = get_model_and_index(model_key, model_name)
    query_embedding = embedder.encode(pregunta, convert_to_numpy=True)
    distances, indices = search_top_k(query_embedding, index, k=top_k)
    
    contexto = []
    context_text = ""
    for i, (dist, idx) in enumerate(zip(distances, indices)):
        if idx == -1 or idx >= len(chunks_data):
            continue
            
        chunk_info = chunks_data[idx]
        contexto.append({
            "filename": chunk_info["filename"],
            "text": chunk_info["text"],
            "distance": float(dist)
        })
        context_text += f"\n--- Documento: {chunk_info['filename']} ---\n{chunk_info['text']}\n"
        
    return contexto, context_text
