from flask import Blueprint, request, jsonify, render_template
from app.services.agent_service import manejar_pregunta

agent_bp = Blueprint('agent', __name__)

@agent_bp.route("/")
def home():
    return render_template("final.html")

@agent_bp.route("/chat", methods=["POST"])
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
