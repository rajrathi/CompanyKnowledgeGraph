#!/usr/bin/env python3
"""
Simplified debug script to test context building with known graph data
"""

import sys
import os
sys.path.append('/Users/rajrathi/Developer/code/ERAv4/CompanyKnowledgeGraph/backend')

def debug_simple_context():
    """Debug context building with mock data"""
    
    print("🔍 Debug: Context Building (Simplified)")
    print("=" * 50)
    
    try:
        # Load environment
        from dotenv import load_dotenv
        load_dotenv()
        
        from config import GraphRAGConfig
        from graph_client import GremlinGraphClient
        from rag_pipeline import GraphRAGPipeline
        
        # Initialize just graph client
        config = GraphRAGConfig.from_env()
        graph_client = GremlinGraphClient(endpoint=config.gremlin_endpoint)
        
        print("✅ Graph client initialized")
        
        # Test direct graph query
        print("\n🔍 Testing Direct Graph Query")
        companies = graph_client.find_companies_by_investor("Microsoft")
        print(f"Found {len(companies)} companies invested by Microsoft:")
        for i, company in enumerate(companies):
            print(f"  {i+1}. {company}")
        
        # Mock the other components to test context building
        print("\n🔍 Testing Context Building")
        
        # Create mock semantic results
        mock_semantic_results = {
            'investors': [
                {
                    'metadata': {'name': 'Microsoft'},
                    'similarity_score': 0.95
                }
            ],
            'companies': []
        }
        
        # Create mock intent analysis
        mock_intent = {
            'intent': 'find_investors',
            'entity_types': ['investors', 'companies'],
            'entities': ['Microsoft'],
            'filters': {},
            'query_type': 'relationship'
        }
        
        # Create a minimal RAG pipeline instance to access the context building method
        from embedding_client import GeminiEmbeddingClient, GeminiLLMClient
        
        # Create dummy clients (we won't use them)
        dummy_embedding_client = type('DummyEmbedding', (), {
            'get_collection_stats': lambda: {'companies': 14, 'investors': 82}
        })()
        dummy_llm_client = type('DummyLLM', (), {})()
        
        pipeline = GraphRAGPipeline(
            graph_client=graph_client,
            embedding_client=dummy_embedding_client,
            llm_client=dummy_llm_client
        )
        
        print("✅ Pipeline created")
        
        # Test graph expansion
        print("\n🔍 Testing Graph Expansion")
        graph_context = pipeline._expand_graph_context(mock_semantic_results, mock_intent)
        
        print(f"Graph context structure:")
        for key, value in graph_context.items():
            print(f"  {key}: {len(value) if isinstance(value, list) else value}")
            if isinstance(value, list) and value:
                # Show first item details
                first_item = value[0]
                if isinstance(first_item, dict):
                    print(f"    Example item keys: {list(first_item.keys())}")
                    print(f"    Example item: {first_item}")
        
        # Test context package building
        print("\n🔍 Testing Context Package Building")
        context_package = pipeline._build_context_package(
            query="What companies did Microsoft invest in?",
            semantic_results=mock_semantic_results,
            graph_context=graph_context,
            intent_analysis=mock_intent
        )
        
        print(f"\nContext package length: {len(context_package)} characters")
        print("\n--- CONTEXT PACKAGE ---")
        print(context_package)
        print("--- END CONTEXT PACKAGE ---")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    debug_simple_context()
