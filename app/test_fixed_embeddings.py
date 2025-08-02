#!/usr/bin/env python3
"""
test_fixed_embeddings.py
------------------------
Test específico para verificar que los embeddings funcionan correctamente
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from cohere_embeddings import CohereEmbeddings, get_embeddings

def test_embeddings_basic():
    """Test básico de embeddings"""
    print("=== Test Básico de Embeddings ===")
    
    try:
        embeddings = CohereEmbeddings()
        
        # Test 1: Embedding de documentos
        print("\n1. Probando embed_documents...")
        test_docs = [
            "Python es un lenguaje de programación",
            "Las funciones se definen con def",
            "Los módulos organizan el código"
        ]
        
        doc_embeddings = embeddings.embed_documents(test_docs)
        
        if doc_embeddings:
            print(f"✅ Generados {len(doc_embeddings)} embeddings de documentos")
            print(f"✅ Dimensión de cada embedding: {len(doc_embeddings[0])}")
            print(f"✅ Primer embedding (5 valores): {doc_embeddings[0][:5]}")
        else:
            print("❌ No se generaron embeddings de documentos")
            return False
        
        # Test 2: Embedding de consulta
        print("\n2. Probando embed_query...")
        query = "¿Cómo definir una función en Python?"
        query_embedding = embeddings.embed_query(query)
        
        if query_embedding:
            print(f"✅ Generado embedding de consulta")
            print(f"✅ Dimensión: {len(query_embedding)}")
            print(f"✅ Primeros 5 valores: {query_embedding[:5]}")
        else:
            print("❌ No se generó embedding de consulta")
            return False
        
        # Test 3: Función auxiliar get_embeddings
        print("\n3. Probando get_embeddings...")
        aux_embeddings = get_embeddings(["Test de función auxiliar"])
        
        if aux_embeddings and len(aux_embeddings) == 1:
            print("✅ Función get_embeddings funciona correctamente")
        else:
            print("❌ Función get_embeddings falló")
            return False
        
        print("\n🎉 ¡Todos los tests pasaron!")
        return True
        
    except Exception as e:
        print(f"❌ Error en test: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_vector_store_integration():
    """Test de integración con vector store"""
    print("\n=== Test de Integración con Vector Store ===")
    
    try:
        from vector_store import initialize_vector_store
        
        # Crear datos de prueba pequeños
        test_data = [
            "Python es interpretado",
            "JavaScript es dinámico", 
            "Java es compilado"
        ]
        
        print("Inicializando vector store de prueba...")
        vector_store = initialize_vector_store(test_data)
        
        if vector_store:
            print("✅ Vector store creado exitosamente")
            
            # Hacer una búsqueda de prueba
            retriever = vector_store.as_retriever(search_kwargs={"k": 2})
            results = retriever.get_relevant_documents("lenguaje interpretado")
            
            if results:
                print(f"✅ Búsqueda funcionó: {len(results)} resultados")
                return True
            else:
                print("❌ Búsqueda no devolvió resultados")
                return False
        else:
            print("❌ No se pudo crear vector store")
            return False
            
    except Exception as e:
        print(f"❌ Error en integración: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Ejecutando Tests de Embeddings Corregidos\n")
    
    # Test básico
    basic_ok = test_embeddings_basic()
    
    if basic_ok:
        # Test de integración
        integration_ok = test_vector_store_integration()
        
        if integration_ok:
            print("\n🎉 ¡TODOS LOS TESTS EXITOSOS!")
            print("✅ El sistema está listo para usar")
        else:
            print("\n⚠️  Tests básicos OK, pero hay problemas de integración")
    else:
        print("\n❌ Tests básicos fallaron. Revisa la configuración.")
    
    print("\n📋 Si todos los tests pasan, ejecuta:")
    print("   streamlit run app.py")