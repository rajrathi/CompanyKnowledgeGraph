#!/usr/bin/env python3
"""
Debug script to test entity extraction and relationship detection

For comprehensive relationship testing with file logging, use:
    python debug_relationships.py

This script provides basic entity extraction testing.
"""

import os
import sys
sys.path.append('backend')

# Load environment variables manually
def load_env():
    try:
        with open('.env', 'r') as f:
            for line in f:
                if '=' in line and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value
    except FileNotFoundError:
        print("Warning: .env file not found")

load_env()

from embedding_client import GeminiEmbeddingClient, GeminiLLMClient
from graph_client import GremlinGraphClient
from rag_pipeline import GraphRAGPipeline

def test_entity_extraction():
    """Test entity extraction pipeline"""
    print("🔍 Testing Entity Extraction Pipeline\n")
    print("💡 For comprehensive relationship testing, run: python debug_relationships.py\n")
    
    try:
        # Initialize clients
        print("1. Initializing clients...")
        embedding_client = GeminiEmbeddingClient(chroma_path="./chroma_db")
        llm_client = GeminiLLMClient() 
        graph_client = GremlinGraphClient()
        
        # Test ChromaDB collections
        print("\n2. Checking ChromaDB collections...")
        stats = embedding_client.get_collection_stats()
        for collection, count in stats.items():
            print(f"   {collection}: {count} items")
        
        # Test intent extraction
        test_query = "What companies are Google invested in?"
        print(f"\n3. Testing intent extraction for: '{test_query}'")
        intent_analysis = llm_client.extract_query_intent(test_query)
        print(f"   Intent: {intent_analysis.get('intent', 'unknown')}")
        print(f"   Entities: {intent_analysis.get('entities', [])}")
        print(f"   Entity Types: {intent_analysis.get('entity_types', [])}")
        
        # Test semantic search
        print(f"\n4. Testing semantic search...")
        semantic_results = embedding_client.semantic_search(
            query=test_query,
            entity_types=['investors', 'companies'],
            top_k=3
        )
        
        for entity_type, results in semantic_results.items():
            print(f"   {entity_type}: {len(results)} results")
            for i, result in enumerate(results[:2]):
                name = result['metadata'].get('name', 'unknown')
                score = result.get('similarity_score', 0)
                print(f"     {i+1}. {name} (score: {score:.3f})")
                if not name or name == 'unknown':
                    print(f"        DEBUG: metadata = {result['metadata']}")
                    print(f"        DEBUG: document = {result.get('document', 'no document')[:50]}...")
        
        # Test graph query
        print(f"\n5. Testing graph query for Google...")
        companies = graph_client.find_companies_by_investor("Google")
        print(f"   Found {len(companies)} companies invested by Google:")
        for company in companies:
            print(f"     - {company.get('name', 'unknown')}")
        
        # Test full pipeline
        print(f"\n6. Testing full RAG pipeline...")
        rag_pipeline = GraphRAGPipeline(graph_client, embedding_client, llm_client)
        result = rag_pipeline.process_query(test_query, top_k=5)
        
        print(f"   LLM Response: {result.get('llm_response', 'No response')[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_entity_extraction()
    print(f"\n{'✅ Tests completed successfully!' if success else '❌ Tests failed!'}")
