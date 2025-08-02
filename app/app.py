# .\gym-assistant-env\Scripts\activate

import streamlit as st
import logging
import os

# Configurar logging
logging.basicConfig(level=logging.INFO)

from backend import handle_query
from data_loader import load_data
from vector_store import initialize_vector_store

# Configuración de la página
st.set_page_config(page_title="Nutrilac Bot (Cohere)", page_icon="🤰🏻", layout="wide")

# --- LÓGICA DE INICIALIZACIÓN MEJORADA ---
VECTOR_STORE_DIR = os.path.join(os.path.dirname(__file__), "..", "vector_store")

# Solo crear el vector store si no existe
if not os.path.exists(VECTOR_STORE_DIR) or not os.listdir(VECTOR_STORE_DIR):
    print("\n=== Vector Store no encontrado. Iniciando creación con Cohere embeddings. ===")
    print("Este proceso puede tardar varios minutos y solo se ejecuta una vez.")
    
    data = load_data()
    if data:
        initialize_vector_store(data)
    else:
        print("ERROR: No se pudieron cargar los datos del PDF para crear el Vector Store.")
else:
    print(f"\n=== Vector Store encontrado en '{VECTOR_STORE_DIR}'. Saltando creación. ===")

# --- INICIALIZACIÓN DE ESTADÍSTICAS EN SESSION STATE ---
if "total_tokens" not in st.session_state:
    st.session_state.total_tokens = 0
if "total_cost_usd" not in st.session_state:
    st.session_state.total_cost_usd = 0.0
if "last_query_info" not in st.session_state:
    st.session_state.last_query_info = {}

# --- BARRA LATERAL CON INFO DE COHERE ---
with st.sidebar:
    st.title("📊 Estadísticas de Uso")
    st.caption("Powered by Cohere command-r")
    st.markdown("---")
    st.subheader("Última Consulta")
    if st.session_state.last_query_info:
        st.text(f"Tokens: {st.session_state.last_query_info.get('total_tokens', 0)}")
        st.text(f"Coste (USD): ${st.session_state.last_query_info.get('total_cost_usd', 0):.6f}")
    else:
        st.text("Aún no se han procesado consultas.")
    
    st.markdown("---")
    st.subheader("Total de la Sesión")
    st.text(f"Tokens: {st.session_state.total_tokens}")
    st.text(f"Coste (USD): ${st.session_state.total_cost_usd:.6f}")

st.title("Nutrilac Bot 🤰🏻")
st.caption("Asistente con IA de Cohere - embed-multilingual-v3.0 + command-r")

# Inicializar historial
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "bot", 
        "content": """¡Hola! Soy **Nutrilac Bot** potenciado por **Cohere**.

Ahora uso el modelo **command-r** para generar respuestas y **embed-multilingual-v3.0** para búsqueda semántica.

**Puedes preguntarme sobre:**
*   La importancia del ácido fólico antes del embarazo.
*   Recomendaciones nutricionales durante la lactancia.
*   Alimentos que se deben evitar para prevenir la toxoplasmosis.
*   Consejos para una dieta equilibrada durante el embarazo.
*   Las necesidades de calcio y hierro durante la gestación.
*   Beneficios de la leche materna para el bebé.

Simplemente escribe tu pregunta y buscaré la información más relevante. ¿En qué puedo ayudarte?"""
    }]

# Input del usuario
user_input = st.chat_input("Pregunta sobre la documentación de Python...")

# Procesar mensaje del usuario
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Llamar al backend con Cohere
    result_data = handle_query(user_input, st.session_state.messages)
    response = result_data["answer"]
    st.session_state.messages.append({"role": "bot", "content": response})

    # Actualizar estadísticas
    st.session_state.total_tokens += result_data.get("total_tokens", 0)
    st.session_state.total_cost_usd += result_data.get("total_cost_usd", 0)
    st.session_state.last_query_info = {
        "total_tokens": result_data.get("total_tokens", 0),
        "total_cost_usd": result_data.get("total_cost_usd", 0)
    }
    
    # Forzar re-ejecución
    st.rerun()

# Mostrar historial del chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])