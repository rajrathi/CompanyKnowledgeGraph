#!/usr/bin/env python3
"""
Debug script to test context package formation
"""

import sys
import os
sys.path.append('/Users/rajrathi/Developer/code/ERAv4/CompanyKnowledgeGraph/backend')

from config import GraphRAGConfig
from graph_client import GremlinGraphClient
from embedding_client import GeminiEmbeddingClient, GeminiLLMClient
from rag_pipeline import GraphRAGPipeline

def debug_context_formation():
    """Debug the context package formation process"""
    
    print("🔍 Debug: Context Package Formation")
    print("=" * 50)
    
    try:
        # Load environment
        from dotenv import load_dotenv
        load_dotenv()
        
        # Initialize clients
        config = GraphRAGConfig.from_env()
        graph_client = GremlinGraphClient(endpoint=config.gremlin_endpoint)
        embedding_client = GeminiEmbeddingClient(
            api_key=config.google_api_key, 
            chroma_path=config.chroma_db_path
        )
        llm_client = GeminiLLMClient(api_key=config.google_api_key)
        
        pipeline = GraphRAGPipeline(
            graph_client=graph_client,
            embedding_client=embedding_client,
            llm_client=llm_client
        )
        
        print("✅ Pipeline initialized")
        
        # Test query
        query = "What companies did Microsoft invest in?"
        
        # Step 1: Intent analysis
        print("\n🔍 Step 1: Intent Analysis")
        intent_analysis = llm_client.extract_query_intent(query)
        print(f"Intent: {intent_analysis}")
        
        # Step 2: Semantic search
        print("\n🔍 Step 2: Semantic Search")
        semantic_results = embedding_client.semantic_search(
            query=query,
            entity_types=intent_analysis.get('entity_types', ['companies']),
            top_k=5
        )
        print(f"Semantic results:")
        for entity_type, results in semantic_results.items():
            print(f"  {entity_type}: {len(results)} results")
            for i, result in enumerate(results[:2]):
                print(f"    {i+1}. {result.get('metadata', {}).get('name', 'Unknown')} (score: {result.get('similarity_score', 0):.3f})")
        
        # Step 3: Graph expansion
        print("\n🔍 Step 3: Graph Expansion")
        graph_context = pipeline._expand_graph_context(semantic_results, intent_analysis)
        print(f"Graph context structure:")
        for key, value in graph_context.items():
            print(f"  {key}: {len(value) if isinstance(value, list) else value}")
            if isinstance(value, list) and value:
                # Show first item as example
                first_item = value[0]
                if isinstance(first_item, dict):
                    print(f"    Example: {first_item.get('name', str(first_item)[:100])}")
        
        # Step 4: Context package building
        print("\n🔍 Step 4: Context Package Building")
        context_package = pipeline._build_context_package(
            query=query,
            semantic_results=semantic_results,
            graph_context=graph_context,
            intent_analysis=intent_analysis
        )
        
        print(f"Context package length: {len(context_package)} characters")
        print("\n--- CONTEXT PACKAGE ---")
        print(context_package)
        print("--- END CONTEXT PACKAGE ---")
        
        # Step 5: Test LLM with this context
        print("\n🔍 Step 5: LLM Response with Context")
        llm_response = llm_client.generate_response(query, context_package)
        print(f"\nLLM Response ({len(llm_response)} chars):")
        print(llm_response)
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    debug_context_formation()
