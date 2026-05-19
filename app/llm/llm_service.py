import requests

API_URL = "http://localhost:1234/v1/chat/completions"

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
