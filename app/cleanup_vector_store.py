#!/usr/bin/env python3
"""
cleanup_vector_store.py
----------------------
Script para limpiar y recrear el vector store
"""

import os
import shutil

def cleanup_vector_store():
    """Elimina el vector store existente para forzar recreación"""
    vector_store_paths = [
        "vector_store",
        "../vector_store",
        os.path.join(os.path.dirname(__file__), "vector_store"),
        os.path.join(os.path.dirname(__file__), "..", "vector_store")
    ]
    
    cleaned = False
    
    for path in vector_store_paths:
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
                print(f"✅ Eliminado vector store en: {path}")
                cleaned = True
            except Exception as e:
                print(f"❌ Error eliminando {path}: {e}")
    
    if not cleaned:
        print("ℹ️  No se encontraron vector stores para limpiar")
    else:
        print("🔄 Vector store limpiado. Se recreará en la próxima ejecución.")

if __name__ == "__main__":
    print("=== Limpiando Vector Store ===")
    cleanup_vector_store()
    print("\n📋 Próximos pasos:")
    print("1. Ejecuta: python debug_cohere_api.py")
    print("2. Corrige cohere_embeddings.py según los resultados")
    print("3. Ejecuta: streamlit run app/app.py")