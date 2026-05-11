import os
from sentence_transformers import SentenceTransformer
from rag_faiss_utils import load_documents, chunk_text, build_faiss_index, save_index_and_chunks

# Directorios
DOCS_DIR = "documentos"
INDEX_DIR = "index"

# Modelos para el reto final
MODELS = {
    "model_1": "all-MiniLM-L6-v2",
    "model_2": "paraphrase-multilingual-MiniLM-L12-v2"
}

def main():
    print(f"Cargando documentos desde '{DOCS_DIR}'...")
    docs = load_documents(DOCS_DIR)
    
    if not docs:
        print(f"No se encontraron documentos en '{DOCS_DIR}'. Crea algunos .txt allí.")
        return

    # Troceado (Chunking)
    chunks_data = []
    chunk_id = 0
    for doc in docs:
        text_chunks = chunk_text(doc["text"], chunk_size=400, overlap=50)
        for chunk in text_chunks:
            if chunk:
                chunks_data.append({
                    "id": chunk_id,
                    "filename": doc["filename"],
                    "text": chunk
                })
                chunk_id += 1
                
    print(f"Se han generado {len(chunks_data)} chunks en total.")

    # Generación de embeddings e índices para cada modelo
    for model_key, model_name in MODELS.items():
        print(f"\nProcesando modelo: {model_name} ({model_key})")
        print("Cargando modelo de embeddings (esto puede tardar la primera vez)...")
        embedder = SentenceTransformer(model_name)
        
        texts_to_embed = [item["text"] for item in chunks_data]
        
        print("Generando embeddings...")
        embeddings = embedder.encode(texts_to_embed, convert_to_numpy=True)
        
        print("Construyendo índice FAISS...")
        index = build_faiss_index(embeddings)
        
        index_path = os.path.join(INDEX_DIR, f"{model_key}_faiss.index")
        chunks_path = os.path.join(INDEX_DIR, f"{model_key}_chunks.json")
        
        print(f"Guardando índice en {index_path}...")
        save_index_and_chunks(index, chunks_data, index_path, chunks_path)
    
    print("\n¡Proceso de indexación completado exitosamente!")

if __name__ == "__main__":
    main()
