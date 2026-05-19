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

def detectar_intencion(texto):
    keywords_magia = ["hada", "magia", "hechizo", "transformacion", "escuela", "alfea", "poder", "trix", "especialista", "enchantix", "believix", "bloom", "stella", "flora", "musa", "tecna", "aisha", "layla"]
    if any(k in texto for k in keywords_magia):
        return "dimensión_mágica"
    return "general"
