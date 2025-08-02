from langchain_chroma import Chroma
import yaml
import os
from cohere_embeddings import CohereEmbeddings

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

# Paths y configuración
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
VECTOR_STORE_DIR = os.path.join(PROJECT_ROOT, "vector_store")

config = load_config()

def initialize_vector_store(data):
    """
    Crea un almacén vectorial usando embeddings de Cohere.
    """
    print("\n=== Inicializando Vector Store con Cohere ===")
    
    if not data:
        print("ERROR: No hay datos para inicializar el vector store")
        return None
    
    try:
        # Usar embeddings de Cohere en lugar de OpenAI
        embeddings = CohereEmbeddings()
        texts = data
        
        print(f"\n=== {len(texts)} chunks listos para indexación con embed-multilingual-v3.0 ===")
        
        # Asegurar que existe el directorio
        os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

        vector_store = Chroma.from_texts(
            texts=texts,
            embedding=embeddings,
            persist_directory=VECTOR_STORE_DIR
        )
        
        print("\nVector Store creado con Cohere embeddings en:", VECTOR_STORE_DIR)
        return vector_store
        
    except Exception as e:
        print(f"\nERROR al crear vector store: {str(e)}")
        return None

def load_vector_store():
    """
    Carga el almacén vectorial con embeddings de Cohere.
    """
    try:
        if not os.path.exists(VECTOR_STORE_DIR) or not os.listdir(VECTOR_STORE_DIR):
            print(f"ADVERTENCIA: El directorio de Vector Store ({VECTOR_STORE_DIR}) no existe o está vacío.")
            return None

        embeddings = CohereEmbeddings()
        vector_store = Chroma(
            persist_directory=VECTOR_STORE_DIR,
            embedding_function=embeddings
        )
        print(f"INFO: Vector store cargado con embeddings de Cohere desde: {VECTOR_STORE_DIR}")
        return vector_store
    except Exception as e:
        print(f"ERROR: Error al cargar vector store: {str(e)}")
        return None