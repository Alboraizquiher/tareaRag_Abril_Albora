import os
import json
import requests
import datetime
from flask import Flask, render_template, request, jsonify
from sentence_transformers import SentenceTransformer
from rag_faiss_utils import load_index_and_chunks, search_top_k

app = Flask(__name__)

# Configuración API Local (LM Studio / Ollama)
API_URL = "http://localhost:1234/v1/chat/completions"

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
        
        index, chunks = load_index_and_chunks(index_path, chunks_path)
        if index is None:
            raise Exception(f"Índice para {model_key} no encontrado. Por favor, ejecuta build_index.py primero.")
            
        index_cache[model_key] = index
        chunks_cache[model_key] = chunks
        
    return embedder_cache[model_key], index_cache[model_key], chunks_cache[model_key]

# 5.1 Preprocesado
def preprocesar_input(texto):
    texto = texto.lower()
    texto = " ".join(texto.split())
    
    ERRORES = {
        "internat": "internet",
        "ruter": "router",
        "funksiona": "funciona",
        "blum": "bloom",
        "mussa": "musa",
        "teccha": "tecna",
        "layla": "aisha",
        "enchantis": "enchantix"
    }
    
    for mal, bien in ERRORES.items():
        texto = texto.replace(mal, bien)
        
    return texto

# Detección de Intención
def detectar_intencion(texto):
    keywords_magia = ["hada", "magia", "hechizo", "transformacion", "escuela", "alfea", "poder", "trix", "especialista", "enchantix", "believix", "bloom", "stella", "flora", "musa", "tecna", "aisha", "layla"]
    if any(k in texto for k in keywords_magia):
        return "dimensión_mágica"
    return "general"

# 5.5 Lógica de decisión
def es_respuesta_valida(respuesta, contexto):
    print(f">>>> EVALUANDO RESPUESTA LLM: '{respuesta}' (Longitud: {len(respuesta)}) <<<<")
    if len(contexto) == 0:
        return False
        
    if "no tengo información" in respuesta.lower() or "no hay información en el contenido proporcionado" in respuesta.lower():
        return False
        
    if len(respuesta) < 20:
        return False
        
    return True

# 5.6 Escalado
def escalar_a_humano(pregunta, motivo="Respuesta inválida", respuesta_llm=""):
    # Logging de escalados
    with open("escalados.log", "a", encoding="utf-8") as f:
        fecha = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{fecha}] PREGUNTA: '{pregunta}' | MOTIVO: {motivo} | LLM: '{respuesta_llm}'\n")
    return "No he podido resolver tu problema. Te paso con un agente."

# 5.4 Generación
def llamar_llm(prompt, model_name="local-model"):
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "Eres un asistente experto. Debes responder usando ÚNICAMENTE la información del contexto. Genera respuestas completas y detalladas de al menos 2 oraciones. Si la información no está en el contexto, responde EXACTAMENTE: 'no tengo información'."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0,
        "max_tokens": 150
    }
    
    try:
        response = requests.post(API_URL, json=payload, headers=headers, timeout=180)
        response.raise_for_status()
        response_data = response.json()
        return response_data["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"Error comunicando con LLM: {e}")
        return "no tengo información. (Error de conexión con el LLM)"

# 5.7 Pipeline completo
def manejar_pregunta(pregunta, model_key, model_name, top_k):
    # 5.1 Preprocesado
    limpio = preprocesar_input(pregunta)
    
    # Detección de intención
    intencion = detectar_intencion(limpio)
    
    # 5.2 Recuperación (RAG)
    try:
        embedder, index, chunks_data = get_model_and_index(model_key, model_name)
    except Exception as e:
        return str(e), []
        
    query_embedding = embedder.encode(limpio, convert_to_numpy=True)
    distances, indices = search_top_k(query_embedding, index, k=top_k)
    
    contexto = []
    context_text = ""
    for i, (dist, idx) in enumerate(zip(distances, indices)):
        if idx == -1 or idx >= len(chunks_data):
            continue
            
        chunk_info = chunks_data[idx]
        # Validar un umbral de distancia si es necesario, pero por ahora tomamos los top k
        contexto.append({
            "filename": chunk_info["filename"],
            "text": chunk_info["text"],
            "distance": float(dist)
        })
        context_text += f"\n--- Documento: {chunk_info['filename']} ---\n{chunk_info['text']}\n"
    
    # 5.3 Prompt
    prompt = f"""Contexto disponible:
{context_text}

Instrucciones: 
1. Responde a la pregunta del usuario usando SOLO el contexto de arriba.
2. Si el usuario te da solo un nombre (por ejemplo "Bloom" o "Flora"), explica todo lo que sepas de esa persona usando el contexto.
3. Tu respuesta debe ser detallada y tener más de 20 caracteres obligatoriamente.
4. Si la respuesta no está en el contexto, escribe exactamente: "no tengo información".

Pregunta del usuario: {pregunta}

Respuesta:"""

    # 5.4 Generación
    respuesta = llamar_llm(prompt)
    
    # 5.5 y 5.6 Decisión y Escalado
    escalado = False
    if not es_respuesta_valida(respuesta, contexto):
        respuesta = escalar_a_humano(pregunta, motivo="La IA falló la validación.", respuesta_llm=respuesta)
        escalado = True
        
    return respuesta, contexto, escalado, intencion, limpio

@app.route("/")
def home():
    return render_template("final.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    question = data.get("question", "")
    top_k = int(data.get("top_k", 3))
    model_combo = data.get("model", "model_1|all-MiniLM-L6-v2")
    
    if not question:
        return jsonify({"error": "No has proporcionado una pregunta."}), 400
        
    m_split = model_combo.split("|")
    model_key = m_split[0]
    model_name = m_split[1] if len(m_split) > 1 else m_split[0]
    
    # 5.7 Llamada al pipeline
    respuesta, contexto, escalado, intencion, input_limpio = manejar_pregunta(question, model_key, model_name, top_k)
    
    return jsonify({
        "response": respuesta,
        "chunks": contexto,
        "escalado": escalado,
        "intencion": intencion,
        "input_limpio": input_limpio
    })

if __name__ == "__main__":
    app.run(debug=True, port=5001)  # Usamos el puerto 5001 para no interferir con el app.py original
