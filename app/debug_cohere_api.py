#!/usr/bin/env python3
"""
debug_cohere_api.py
------------------
Script para depurar la estructura de respuestas de la API de Cohere
"""

import cohere
import yaml
import json

def load_config():
    """Carga la configuración"""
    try:
        with open("config.yaml", "r") as file:
            return yaml.safe_load(file)
    except FileNotFoundError:
        print("❌ No se encontró config.yaml")
        return None

def debug_embeddings_response():
    """Depura la estructura de respuesta de embeddings"""
    config = load_config()
    if not config:
        return
    
    try:
        print("=== Depurando API de Cohere ===\n")
        
        # Crear cliente
        client = cohere.ClientV2(config["cohere_api_key"])
        
        # Texto de prueba
        test_texts = ["Hola mundo", "Python es genial"]
        
        print("📤 Enviando solicitud de embeddings...")
        response = client.embed(
            texts=test_texts,
            model="embed-multilingual-v3.0",
            input_type="search_document",
            embedding_types=["float"]
        )
        
        print("📥 Respuesta recibida!\n")
        
        # Inspeccionar la estructura completa
        print("🔍 Estructura de la respuesta:")
        print(f"Tipo de response: {type(response)}")
        print(f"Atributos de response: {[attr for attr in dir(response) if not attr.startswith('_')]}")
        
        print(f"\n🔍 Estructura de response.embeddings:")
        print(f"Tipo: {type(response.embeddings)}")
        print(f"Atributos: {[attr for attr in dir(response.embeddings) if not attr.startswith('_')]}")
        
        # Intentar acceder a los embeddings de diferentes maneras
        embeddings = None
        
        # Método 1: Intentar float_
        try:
            if hasattr(response.embeddings, 'float_'):
                embeddings = response.embeddings.float_
                print(f"✅ Método 1 (float_): {type(embeddings)}, longitud: {len(embeddings)}")
                if embeddings and hasattr(embeddings[0], 'values'):
                    print(f"   Primer embedding tiene 'values': {len(embeddings[0].values)} dimensiones")
                elif isinstance(embeddings[0], list):
                    print(f"   Primer embedding es lista: {len(embeddings[0])} dimensiones")
        except Exception as e:
            print(f"❌ Método 1 falló: {e}")
        
        # Método 2: Intentar float
        try:
            if hasattr(response.embeddings, 'float'):
                embeddings = response.embeddings.float
                print(f"✅ Método 2 (float): {type(embeddings)}, longitud: {len(embeddings)}")
        except Exception as e:
            print(f"❌ Método 2 falló: {e}")
        
        # Método 3: Acceso directo
        try:
            embeddings = response.embeddings
            if isinstance(embeddings, list):
                print(f"✅ Método 3 (directo): {type(embeddings)}, longitud: {len(embeddings)}")
        except Exception as e:
            print(f"❌ Método 3 falló: {e}")
        
        # Mostrar muestra del primer embedding
        if embeddings:
            first_emb = embeddings[0]
            print(f"\n📊 Primer embedding:")
            print(f"Tipo: {type(first_emb)}")
            print(f"Atributos: {[attr for attr in dir(first_emb) if not attr.startswith('_')]}")
            
            # Intentar extraer valores
            if hasattr(first_emb, 'values'):
                values = first_emb.values
                print(f"✅ Valores extraídos: {len(values)} dimensiones")
                print(f"Primeros 5 valores: {values[:5]}")
            elif isinstance(first_emb, list):
                print(f"✅ Es una lista directa: {len(first_emb)} dimensiones")
                print(f"Primeros 5 valores: {first_emb[:5]}")
        
    except Exception as e:
        print(f"❌ Error general: {e}")
        import traceback
        traceback.print_exc()

def test_query_embedding():
    """Prueba embeddings para consultas"""
    config = load_config()
    if not config:
        return
    
    try:
        print("\n=== Probando embedding de consulta ===")
        
        client = cohere.ClientV2(config["cohere_api_key"])
        
        response = client.embed(
            texts=["¿Qué es Python?"],
            model="embed-multilingual-v3.0",
            input_type="search_query",
            embedding_types=["float"]
        )
        
        print("📥 Respuesta de consulta recibida!")
        print(f"Tipo: {type(response.embeddings)}")
        
        # Intentar extraer
        if hasattr(response.embeddings, 'float_'):
            emb = response.embeddings.float_[0]
            if hasattr(emb, 'values'):
                print(f"✅ Query embedding: {len(emb.values)} dimensiones")
            else:
                print(f"❌ Query embedding sin 'values': {type(emb)}")
        
    except Exception as e:
        print(f"❌ Error en query: {e}")

if __name__ == "__main__":
    debug_embeddings_response()
    test_query_embedding()
    
    print("\n=== Depuración completada ===")
    print("📋 Usa esta información para corregir cohere_embeddings.py")