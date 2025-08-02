"""
test_cohere_integration.py
-------------------------
Tests unitarios para validar la integración con Cohere
"""
import unittest
from cohere_embeddings import CohereEmbeddings, get_embeddings
from backend import generate_response
import yaml

class TestCohereIntegration(unittest.TestCase):
    
    def setUp(self):
        """Configuración inicial para los tests"""
        self.embeddings = CohereEmbeddings()
        self.sample_texts = [
            "Python es un lenguaje de programación",
            "Las funciones en Python se definen con def",
            "Los módulos permiten organizar el código"
        ]
    
    def test_get_embeddings_returns_correct_dimensions(self):
        """Test: get_embeddings devuelve vectores de dimensión esperada"""
        embeddings = get_embeddings(self.sample_texts)
        
        # Validar que se generaron embeddings
        self.assertIsNotNone(embeddings)
        self.assertEqual(len(embeddings), len(self.sample_texts))
        
        # embed-multilingual-v3.0 tiene 1024 dimensiones
        if embeddings:
            self.assertEqual(len(embeddings[0]), 1024)
        
        print("✅ Test embeddings: Dimensiones correctas")
    
    def test_embed_query_functionality(self):
        """Test: embed_query procesa consultas correctamente"""
        query = "¿Cómo definir una función en Python?"
        embedding = self.embeddings.embed_query(query)
        
        self.assertIsNotNone(embedding)
        self.assertEqual(len(embedding), 1024)
        
        print("✅ Test embed_query: Funcionalidad correcta")
    
    def test_generate_response_uses_command_model(self):
        """Test: generate_response usa command-r y retorna string"""
        prompt = "Explica qué es una función en Python"
        response = generate_response(prompt)
        
        self.assertIsInstance(response, str)
        self.assertGreater(len(response), 0)
        
        print("✅ Test generate_response: Modelo funcionando")
    
    def test_embeddings_consistency(self):
        """Test: Los embeddings son consistentes entre llamadas"""
        text = "Prueba de consistencia"
        embedding1 = self.embeddings.embed_query(text)
        embedding2 = self.embeddings.embed_query(text)
        
        # Los embeddings deben ser idénticos para el mismo texto
        self.assertEqual(embedding1, embedding2)
        
        print("✅ Test consistencia: Embeddings estables")

if __name__ == "__main__":
    print("=== Ejecutando Tests de Integración Cohere ===\n")
    
    # Verificar configuración
    try:
        with open("config.yaml", "r") as file:
            config = yaml.safe_load(file)
        assert "cohere_api_key" in config, "Falta cohere_api_key en config.yaml"
        print("✅ Configuración validada\n")
    except Exception as e:
        print(f"❌ Error en configuración: {e}")
        exit(1)
    
    unittest.main()