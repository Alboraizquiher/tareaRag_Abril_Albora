import os
import json
import requests
from flask import Flask, render_template, request, jsonify
from sentence_transformers import SentenceTransformer
from rag_faiss_utils import load_index_and_chunks, search_top_k

app = Flask(__name__)

# Configuración API Local (LM Studio / Ollama)
API_URL = "http://localhost:1234/v1/chat/completions"

INDEX_DIR = "index"

# Caché de modelos y embeddings para evitar recargas
embedder_cache = {}
index_cache = {}
chunks_cache = {}

def get_model_and_index(model_key, model_name):
    if model_key not in embedder_cache:
        print(f"Cargando modelo {model_name} por primera vez en web...")
        embedder_cache[model_key] = SentenceTransformer(model_name)
        
        index_path = os.path.join(INDEX_DIR, f"{model_key}_faiss.index")
        chunks_path = os.path.join(INDEX_DIR, f"{model_key}_chunks.json")
        
        # Intentamos cargar índice
        index, chunks = load_index_and_chunks(index_path, chunks_path)
        if index is None:
            raise Exception(f"Índice para {model_key} no encontrado. Por favor, ejecuta build_index.py primero.")
            
        index_cache[model_key] = index
        chunks_cache[model_key] = chunks
        
    return embedder_cache[model_key], index_cache[model_key], chunks_cache[model_key]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("question", "")
    top_k = int(data.get("top_k", 3))
    model_combo = data.get("model", "model_1|all-MiniLM-L6-v2")
    max_tokens = int(data.get("max_tokens", 100))
    
    if not question:
        return jsonify({"error": "No has proporcionado una pregunta."}), 400
        
    m_split = model_combo.split("|")
    model_key = m_split[0]
    model_name = m_split[1] if len(m_split) > 1 else m_split[0]

    try:
        embedder, index, chunks_data = get_model_and_index(model_key, model_name)
        
        query_embedding = embedder.encode(question, convert_to_numpy=True)
        distances, indices = search_top_k(query_embedding, index, k=top_k)
        
        recovered_chunks = []
        context_text = ""
        
        for i, (dist, idx) in enumerate(zip(distances, indices)):
            if idx == -1 or idx >= len(chunks_data):
                continue
                
            chunk_info = chunks_data[idx]
            context_text += f"\n--- Documento: {chunk_info['filename']} ---\n{chunk_info['text']}\n"
            
            recovered_chunks.append({
                "filename": chunk_info["filename"],
                "text": chunk_info["text"],
                "distance": float(dist) 
            })
            
        prompt = f"""Responde a la pregunta usando SOLO la información proporcionada en el siguiente contexto. Si no lo sabes o no está en el contexto, indica que no tienes información suficiente. No inventes respuestas.

Contexto:
{context_text}

Pregunta:
{question}

Respuesta:"""

        headers = {"Content-Type": "application/json"}
        payload = {
            "model": "local-model",
            "messages": [
                {"role": "system", "content": "Eres un asistente sumamente estricto. Debes responder ÚNICAMENTE basándote en la información del texto proporcionado en el contexto. Bajo ningún concepto debes inventar información, suponer, ni responder utilizando tu conocimiento previo. Si la respuesta no figura o no es deducible directamente del texto del contexto suministrado, debes decir de forma explícita y literal: 'No hay información en el contenido proporcionado por el RAG para responder a esta pregunta.'"},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens
        }
        
        try:
            response = requests.post(API_URL, json=payload, headers=headers, timeout=60)
            response.raise_for_status()
            response_data = response.json()
            llm_text = response_data["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"Error comunicando con LLM: {e}")
            llm_text = f"Error al comunicar con el LLM local (asegúrate de que esté corriendo en {API_URL}). Detalle: {str(e)}"
            
        return jsonify({
            "response": llm_text,
            "chunks": recovered_chunks
        })
        
    except Exception as e:
        print(f"Error procesando /ask: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
