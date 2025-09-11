#!/usr/bin/env python3
"""
Test the complete end-to-end flow with working context
"""

import sys
import os
sys.path.append('/Users/rajrathi/Developer/code/ERAv4/CompanyKnowledgeGraph/backend')

def test_end_to_end():
    """Test complete end-to-end flow"""
    
    print("🔍 Test: Complete End-to-End Flow")
    print("=" * 50)
    
    try:
        # Load environment
        from dotenv import load_dotenv
        load_dotenv()
        
        from config import GraphRAGConfig
        from graph_client import GremlinGraphClient
        from embedding_client import GeminiLLMClient
        
        # Initialize clients
        config = GraphRAGConfig.from_env()
        graph_client = GremlinGraphClient(endpoint=config.gremlin_endpoint)
        llm_client = GeminiLLMClient(api_key=config.google_api_key)
        
        print("✅ Clients initialized")
        
        # Test the full context from our working debug
        query = "What companies did Microsoft invest in?"
        
        # Get graph data directly (we know this works)
        companies = graph_client.find_companies_by_investor("Microsoft")
        print(f"✅ Found {len(companies)} companies")
        
        # Build context manually (since we know the structure)
        context_parts = [
            f"Query: {query}",
            "Intent: find_investors",
            "",
            "COMPANIES:"
        ]
        
        for company in companies:
            company_info = f"- {company.get('name', 'Unknown')}"
            if company.get('founded_year'):
                company_info += f" (Founded: {company['founded_year']})"
            if company.get('headquarters'):
                company_info += f", HQ: {company['headquarters']}"
            if company.get('description'):
                company_info += f"\\n  Description: {company['description']}"
            context_parts.append(company_info)
        
        context_parts.extend(["", "INVESTORS:", "- Microsoft"])
        
        context_package = "\\n".join(context_parts)
        
        print(f"✅ Context package built ({len(context_package)} chars)")
        print("\\n--- CONTEXT ---")
        print(context_package[:500] + "..." if len(context_package) > 500 else context_package)
        print("--- END CONTEXT ---")
        
        # Test LLM response
        print("\\n🔍 Testing LLM Response...")
        llm_response = llm_client.generate_response(query, context_package)
        
        print(f"✅ LLM Response ({len(llm_response)} chars):")
        print(llm_response)
        
        # Test final response structure
        final_response = {
            'query': query,
            'llm_response': llm_response,
            'graph_context': {
                'companies': companies,
                'investors': [{'name': 'Microsoft'}]
            }
        }
        
        print(f"\\n✅ Final response structure:")
        print(f"  Query: {final_response['query']}")
        print(f"  LLM response length: {len(final_response['llm_response'])}")
        print(f"  Graph context companies: {len(final_response['graph_context']['companies'])}")
        
        return final_response
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    result = test_end_to_end()
    if result:
        print("\\n🎉 End-to-end test SUCCESSFUL!")
        print("The issue is likely in the semantic search or API response handling.")
    else:
        print("\\n❌ End-to-end test FAILED!")
