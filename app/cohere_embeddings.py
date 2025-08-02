"""
cohere_embeddings.py
-------------------
Implementación de embeddings usando Cohere embed-multilingual-v3.0
"""
import cohere
from typing import List
import yaml
import os

def load_config():
    """Carga la configuración desde config.yaml con manejo de errores"""
    # Buscar config.yaml en múltiples ubicaciones
    possible_paths = [
        "config.yaml",  # En el directorio actual
        "../config.yaml",  # Un nivel arriba
        os.path.join(os.path.dirname(__file__), "config.yaml"),  # Mismo directorio que el script
        os.path.join(os.path.dirname(__file__), "..", "config.yaml"),  # Un nivel arriba del script
    ]
    
    for config_path in possible_paths:
        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as file:
                    return yaml.safe_load(file)
            except Exception as e:
                print(f"Error leyendo {config_path}: {e}")
                continue
    
    # Si no encuentra config.yaml, crear uno de ejemplo
    print("⚠️  No se encontró config.yaml. Creando archivo de ejemplo...")
    example_config = {"cohere_api_key": "TU_CLAVE_DE_COHERE_AQUI"}
    
    with open("config.yaml", "w") as file:
        yaml.dump(example_config, file)
    
    print("📝 Se creó config.yaml. Por favor, añade tu API key de Cohere y ejecuta de nuevo.")
    raise FileNotFoundError("Configura tu API key en config.yaml")

# Cargar configuración al importar
config = load_config()

class CohereEmbeddings:
    def __init__(self):
        """Inicializa el cliente de Cohere con embed-multilingual-v3.0"""
        self.client = cohere.ClientV2(config["cohere_api_key"])  # Usar ClientV2
        self.model = "embed-multilingual-v3.0"
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Genera embeddings para una lista de documentos.
        
        Args:
            texts: Lista de textos a procesar
            
        Returns:
            Lista de vectores de embeddings
        """
        try:
            # Procesar en lotes para evitar límites de API
            batch_size = 10
            all_embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                print(f"Procesando lote {i//batch_size + 1} de {len(texts)//batch_size + 1}")
                
                response = self.client.embed(
                    texts=batch,
                    model=self.model,
                    input_type="search_document",
                    embedding_types=["float"]
                )
                
                # Según el debug: response.embeddings.float_ es una lista directa
                batch_embeddings = response.embeddings.float_
                all_embeddings.extend(batch_embeddings)
            
            print(f"✅ Generados {len(all_embeddings)} embeddings exitosamente")
            return all_embeddings
            
        except Exception as e:
            print(f"ERROR al generar embeddings para documentos: {str(e)}")
            import traceback
            traceback.print_exc()
            return []
    
    def embed_query(self, text: str) -> List[float]:
        """
        Genera embedding para una consulta de búsqueda.
        
        Args:
            text: Texto de la consulta
            
        Returns:
            Vector de embedding
        """
        try:
            response = self.client.embed(
                texts=[text],
                model=self.model,
                input_type="search_query",
                embedding_types=["float"]
            )
            
            # Según el debug: response.embeddings.float_ es una lista directa
            # El primer (y único) elemento es nuestro embedding
            return response.embeddings.float_[0]
                
        except Exception as e:
            print(f"ERROR al generar embedding para consulta: {str(e)}")
            import traceback
            traceback.print_exc()
            return []

def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Función auxiliar para obtener embeddings de una lista de textos.
    
    Args:
        texts: Lista de textos
        
    Returns:
        Lista de vectores de embeddings
    """
    embeddings = CohereEmbeddings()
    return embeddings.embed_documents(texts)