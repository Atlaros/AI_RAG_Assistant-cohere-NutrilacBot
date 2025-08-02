from langchain.chains import ConversationalRetrievalChain
from langchain_cohere import ChatCohere
import cohere
from vector_store import load_vector_store
from langchain.prompts import PromptTemplate
import yaml
import os
from prompts import SYSTEM_TEMPLATE

def load_config():
    """Carga la configuración desde config.yaml con manejo de errores"""
    possible_paths = [
        "config.yaml",
        "../config.yaml",
        os.path.join(os.path.dirname(__file__), "config.yaml"),
        os.path.join(os.path.dirname(__file__), "..", "config.yaml"),
    ]
    
    for config_path in possible_paths:
        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as file:
                    return yaml.safe_load(file)
            except Exception as e:
                continue
    
    raise FileNotFoundError("No se encontró config.yaml. Créalo en el directorio raíz del proyecto.")

# Cargar configuración
config = load_config()

def handle_query(query, messages):
    """
    Procesa consultas usando Cohere command-r como LLM.
    """
    # 1. CONFIGURACIÓN DEL LLM - Usar modelo compatible
    llm = ChatCohere(
        model="command-r",  # Cambiar a modelo más estable
        temperature=0.7,
        cohere_api_key=config["cohere_api_key"],
        max_tokens=1024
    )
    
    # 2. RETRIEVAL: Obtener el vector store
    vector_store = load_vector_store()
    
    # 3. AUGMENTATION: Configurar el prompt
    prompt = PromptTemplate(
        template=SYSTEM_TEMPLATE,
        input_variables=["context", "chat_history", "question"]
    )
    
    # 4. GENERATION: Crear la cadena RAG
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 10}),
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True,
        verbose=True
    )
    
    # Formatear historial
    formatted_history = []
    chat_history_messages = messages[1:-1]
    
    for i in range(0, len(chat_history_messages), 2):
        if i + 1 < len(chat_history_messages):
            user_msg = chat_history_messages[i]
            bot_msg = chat_history_messages[i+1]
            if user_msg['role'] == 'user' and bot_msg['role'] == 'bot':
                formatted_history.append((user_msg['content'], bot_msg['content']))

    try:
        # Procesar con Cohere (sin callback de OpenAI)
        result = chain.invoke({
            "question": query,
            "chat_history": formatted_history
        })
        
        # Estimar tokens para Cohere (aproximación)
        estimated_tokens = estimate_cohere_tokens(query, result["answer"])
        
        return {
            "answer": result["answer"],
            "total_tokens": estimated_tokens["total"],
            "prompt_tokens": estimated_tokens["input"],
            "completion_tokens": estimated_tokens["output"],
            "total_cost_usd": estimated_tokens["cost"]
        }

    except Exception as e:
        print(f"ERROR en handle_query: {str(e)}")
        return {
            "answer": "¡Hola! Soy DocuPy Bot con Cohere. Disculpa, tuve un problema técnico. ¿Podrías reformular tu pregunta?",
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_cost_usd": 0
        }

def estimate_cohere_tokens(query, response):
    """
    Estimación simple de tokens para Cohere.
    En producción, usar la API de tokenización de Cohere.
    """
    # Estimación básica: ~4 caracteres por token
    input_tokens = len(query) // 4
    output_tokens = len(response) // 4
    total_tokens = input_tokens + output_tokens
    
    # Precios aproximados de Cohere (actualizar según pricing oficial)
    cost_per_1k_input = 0.0015  # USD por 1K tokens de entrada
    cost_per_1k_output = 0.002  # USD por 1K tokens de salida
    
    cost = (input_tokens * cost_per_1k_input / 1000) + (output_tokens * cost_per_1k_output / 1000)
    
    return {
        "input": input_tokens,
        "output": output_tokens,
        "total": total_tokens,
        "cost": cost
    }

def generate_response(prompt: str) -> str:
    """
    Función auxiliar para generar respuestas directas con Cohere.
    
    Args:
        prompt: Texto del prompt
        
    Returns:
        Respuesta generada por command-r
    """
    try:
        client = cohere.ClientV2(config["cohere_api_key"])  # Usar ClientV2
        response = client.chat(
            model="command-r",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.7
        )
        return response.message.content[0].text
    except Exception as e:
        print(f"ERROR en generate_response: {str(e)}")
        return "Error al generar respuesta"