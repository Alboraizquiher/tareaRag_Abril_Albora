import datetime
from app.services.state_service import preprocesar_input, detectar_intencion
from app.vectorstore.faiss_manager import retrieve_context
from app.llm.llm_service import llamar_llm

def es_respuesta_valida(respuesta, contexto):
    print(f">>>> EVALUANDO RESPUESTA LLM: '{respuesta}' (Longitud: {len(respuesta)}) <<<<")
    if len(contexto) == 0:
        return False
        
    if "no tengo información" in respuesta.lower() or "no hay información en el contenido proporcionado" in respuesta.lower():
        return False
        
    if len(respuesta) < 20:
        return False
        
    return True

def escalar_a_humano(pregunta, motivo="Respuesta inválida", respuesta_llm=""):
    with open("escalados.log", "a", encoding="utf-8") as f:
        fecha = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{fecha}] PREGUNTA: '{pregunta}' | MOTIVO: {motivo} | LLM: '{respuesta_llm}'\n")
    return "No he podido resolver tu problema. Te paso con un agente."

def manejar_pregunta(pregunta, model_key, model_name, top_k):
    # 5.1 Preprocesado
    limpio = preprocesar_input(pregunta)
    
    # Detección de intención
    intencion = detectar_intencion(limpio)
    
    # 5.2 Recuperación (RAG)
    try:
        contexto, context_text = retrieve_context(limpio, model_key, model_name, top_k)
    except Exception as e:
        return str(e), [], False, "general", limpio
        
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
    respuesta = llamar_llm(prompt, model_name)
    
    # 5.5 y 5.6 Decisión y Escalado
    escalado = False
    if not es_respuesta_valida(respuesta, contexto):
        respuesta = escalar_a_humano(pregunta, motivo="La IA falló la validación.", respuesta_llm=respuesta)
        escalado = True
        
    return respuesta, contexto, escalado, intencion, limpio
