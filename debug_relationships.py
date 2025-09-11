#!/usr/bin/env python3
"""
Comprehensive debug script to test all graph relationship patterns and log results to file
"""

import os
import sys
import logging
from datetime import datetime
from typing import Dict, List, Any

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

# Set up logging to file
log_filename = f"graph_relationships_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler()  # Also log to console for immediate feedback
    ]
)
logger = logging.getLogger(__name__)

class ComprehensiveGraphTester:
    """Test all graph relationship patterns and log results"""
    
    def __init__(self):
        self.embedding_client = GeminiEmbeddingClient()
        self.llm_client = GeminiLLMClient()
        self.graph_client = GremlinGraphClient()
        self.rag_pipeline = GraphRAGPipeline(
            self.graph_client, 
            self.embedding_client, 
            self.llm_client
        )
        
    def log_test_result(self, test_name: str, query_params: str, result: Any, error: Exception = None):
        """Log test results to file"""
        logger.info("=" * 80)
        if error:
            logger.error(f"TEST FAILED - {test_name}")
            logger.error(f"Parameters: {query_params}")
            logger.error(f"Error: {error}")
            logger.error(f"Error Type: {type(error).__name__}")
        else:
            logger.info(f"TEST SUCCESS - {test_name}")
            logger.info(f"Parameters: {query_params}")
            
            if isinstance(result, list):
                logger.info(f"Result Count: {len(result)}")
                if result:
                    logger.info("Sample Results (first 3):")
                    for i, item in enumerate(result[:3], 1):
                        name = item.get('name', 'Unknown')
                        item_id = item.get('id', 'N/A')
                        label = item.get('label', 'Unknown')
                        logger.info(f"  {i}. {name} (ID: {item_id}, Type: {label})")
                        
                        # Log additional relevant fields
                        for key, value in item.items():
                            if key not in ['name', 'id', 'label'] and value:
                                logger.info(f"     {key}: {value}")
                else:
                    logger.info("No results found")
                    
            elif isinstance(result, dict):
                if 'company' in result and result['company']:
                    # Company network result
                    company = result['company']
                    logger.info(f"Company: {company.get('name', 'Unknown')} (ID: {company.get('id', 'N/A')})")
                    logger.info(f"Founders: {len(result.get('founders', []))}")
                    logger.info(f"Investors: {len(result.get('investors', []))}")
                    logger.info(f"Industries: {len(result.get('industries', []))}")
                    logger.info(f"Parent Companies: {len(result.get('parent_companies', []))}")
                    
                    # Log details for each category
                    for category in ['founders', 'investors', 'industries', 'parent_companies']:
                        items = result.get(category, [])
                        if items:
                            logger.info(f"{category.title()}:")
                            for item in items:
                                logger.info(f"  - {item.get('name', 'Unknown')}")
                else:
                    logger.info(f"Result Keys: {list(result.keys())}")
                    for key, value in result.items():
                        if isinstance(value, (list, dict)):
                            logger.info(f"{key}: {type(value).__name__} with {len(value) if hasattr(value, '__len__') else 'unknown'} items")
                        else:
                            logger.info(f"{key}: {value}")
            else:
                logger.info(f"Result: {result}")
        
        logger.info("=" * 80)

    def test_find_companies_by_investor(self):
        """Test finding companies by investor"""
        logger.info("STARTING: Find Companies by Investor Tests")
        
        # Get some real investor names from ChromaDB first
        try:
            investor_search = self.embedding_client.semantic_search(
                query="venture capital firm investor",
                entity_types=['investors'],
                top_k=5
            )
            
            test_investors = []
            if 'investors' in investor_search:
                for result in investor_search['investors']:
                    name = result['metadata'].get('name')
                    if name and name not in test_investors:
                        test_investors.append(name)
            
            # Add some common ones if not found
            if not test_investors:
                test_investors = ["Sequoia Capital", "Andreessen Horowitz", "Google Ventures", "Intel Capital", "Microsoft"]
                
            for investor in test_investors[:5]:  # Test top 5
                try:
                    result = self.graph_client.find_companies_by_investor(investor)
                    self.log_test_result(
                        "Find Companies by Investor",
                        f"investor_name='{investor}'",
                        result
                    )
                except Exception as e:
                    self.log_test_result(
                        "Find Companies by Investor",
                        f"investor_name='{investor}'",
                        None,
                        e
                    )
                    
        except Exception as e:
            logger.error(f"Failed to get investor names: {e}")

    def test_find_companies_by_industry(self):
        """Test finding companies by industry"""
        logger.info("STARTING: Find Companies by Industry Tests")
        
        # Get some real industry names
        try:
            industry_search = self.embedding_client.semantic_search(
                query="technology industry sector",
                entity_types=['industries'],
                top_k=5
            )
            
            test_industries = []
            if 'industries' in industry_search:
                for result in industry_search['industries']:
                    name = result['metadata'].get('name')
                    if name and name not in test_industries:
                        test_industries.append(name)
            
            # Add some common ones if not found
            if not test_industries:
                test_industries = ["Technology", "Healthcare", "Finance", "AI", "Software"]
                
            for industry in test_industries[:5]:  # Test top 5
                try:
                    result = self.graph_client.find_companies_by_industry(industry)
                    self.log_test_result(
                        "Find Companies by Industry",
                        f"industry_name='{industry}'",
                        result
                    )
                except Exception as e:
                    self.log_test_result(
                        "Find Companies by Industry",
                        f"industry_name='{industry}'",
                        None,
                        e
                    )
                    
        except Exception as e:
            logger.error(f"Failed to get industry names: {e}")

    def test_find_investors_by_industry(self):
        """Test finding investors by industry"""
        logger.info("STARTING: Find Investors by Industry Tests")
        
        test_industries = ["Technology", "Healthcare", "AI", "Software", "Finance"]
        
        for industry in test_industries:
            try:
                result = self.graph_client.find_investors_by_industry(industry)
                self.log_test_result(
                    "Find Investors by Industry",
                    f"industry_name='{industry}'",
                    result
                )
            except Exception as e:
                self.log_test_result(
                    "Find Investors by Industry",
                    f"industry_name='{industry}'",
                    None,
                    e
                )

    def test_find_company_network(self):
        """Test finding complete company network"""
        logger.info("STARTING: Find Company Network Tests")
        
        # Get some real company names
        try:
            company_search = self.embedding_client.semantic_search(
                query="technology company startup",
                entity_types=['companies'],
                top_k=5
            )
            
            test_companies = []
            if 'companies' in company_search:
                for result in company_search['companies']:
                    name = result['metadata'].get('name')
                    if name and name not in test_companies:
                        test_companies.append(name)
            
            # Add some common ones if not found
            if not test_companies:
                test_companies = ["Microsoft", "Google", "Apple", "Meta", "Tesla"]
                
            for company in test_companies[:5]:  # Test top 5
                try:
                    result = self.graph_client.find_company_network(company)
                    self.log_test_result(
                        "Find Company Network",
                        f"company_name='{company}'",
                        result
                    )
                except Exception as e:
                    self.log_test_result(
                        "Find Company Network",
                        f"company_name='{company}'",
                        None,
                        e
                    )
                    
        except Exception as e:
            logger.error(f"Failed to get company names: {e}")

    def test_find_companies_by_year_range(self):
        """Test finding companies by founding year range"""
        logger.info("STARTING: Find Companies by Year Range Tests")
        
        test_ranges = [
            (2000, 2005),
            (2006, 2010),
            (2011, 2015),
            (2016, 2020),
            (2021, 2024)
        ]
        
        for start_year, end_year in test_ranges:
            try:
                result = self.graph_client.find_companies_by_year_range(start_year, end_year)
                self.log_test_result(
                    "Find Companies by Year Range",
                    f"start_year={start_year}, end_year={end_year}",
                    result
                )
            except Exception as e:
                self.log_test_result(
                    "Find Companies by Year Range",
                    f"start_year={start_year}, end_year={end_year}",
                    None,
                    e
                )

    def test_get_most_active_investors(self):
        """Test getting most active investors"""
        logger.info("STARTING: Get Most Active Investors Tests")
        
        test_limits = [5, 10, 15, 20]
        
        for limit in test_limits:
            try:
                result = self.graph_client.get_most_active_investors(limit)
                self.log_test_result(
                    "Get Most Active Investors",
                    f"limit={limit}",
                    result
                )
            except Exception as e:
                self.log_test_result(
                    "Get Most Active Investors",
                    f"limit={limit}",
                    None,
                    e
                )

    def test_semantic_search_patterns(self):
        """Test different semantic search patterns"""
        logger.info("STARTING: Semantic Search Pattern Tests")
        
        test_queries = [
            ("Find AI companies", ['companies']),
            ("Show healthcare investors", ['investors']),
            ("Technology industry leaders", ['companies', 'industries']),
            ("Venture capital firms", ['investors']),
            ("Fintech startups", ['companies', 'industries']),
            ("Founders in biotechnology", ['founders', 'industries'])
        ]
        
        for query, entity_types in test_queries:
            try:
                result = self.embedding_client.semantic_search(
                    query=query,
                    entity_types=entity_types,
                    top_k=5
                )
                self.log_test_result(
                    "Semantic Search",
                    f"query='{query}', entity_types={entity_types}",
                    result
                )
            except Exception as e:
                self.log_test_result(
                    "Semantic Search",
                    f"query='{query}', entity_types={entity_types}",
                    None,
                    e
                )

    def test_full_rag_pipeline(self):
        """Test complete RAG pipeline with different query types"""
        logger.info("STARTING: Full RAG Pipeline Tests")
        
        test_queries = [
            "What companies are working in artificial intelligence?",
            "Show me companies founded by successful entrepreneurs",
            "Which venture capital firms invest in healthcare?",
            "What are the most innovative fintech companies?",
            "Find companies that received investment from Google",
            "Who are the top investors in biotechnology?",
            "What companies were founded between 2015 and 2020?",
            "Show me the network around Microsoft"
        ]
        
        for query in test_queries:
            try:
                result = self.rag_pipeline.process_query(query, top_k=5)
                
                # Log structured result
                log_result = {
                    'query': query,
                    'llm_response_length': len(result.get('llm_response', '')),
                    'graph_context_count': len(result.get('graph_context', [])),
                    'semantic_context_count': sum(len(v) for v in result.get('semantic_context', {}).values()),
                    'response_preview': result.get('llm_response', '')[:200] + '...'
                }
                
                self.log_test_result(
                    "Full RAG Pipeline",
                    f"query='{query}'",
                    log_result
                )
            except Exception as e:
                self.log_test_result(
                    "Full RAG Pipeline",
                    f"query='{query}'",
                    None,
                    e
                )

    def test_chromadb_collections(self):
        """Test ChromaDB collection statistics"""
        logger.info("STARTING: ChromaDB Collection Tests")
        
        try:
            stats = self.embedding_client.get_collection_stats()
            self.log_test_result(
                "ChromaDB Collection Stats",
                "get_collection_stats()",
                stats
            )
        except Exception as e:
            self.log_test_result(
                "ChromaDB Collection Stats",
                "get_collection_stats()",
                None,
                e
            )

    def run_all_tests(self):
        """Run comprehensive relationship testing"""
        logger.info("=" * 80)
        logger.info("STARTING COMPREHENSIVE GRAPH RELATIONSHIP TESTING")
        logger.info(f"Log file: {log_filename}")
        logger.info(f"Timestamp: {datetime.now()}")
        logger.info("=" * 80)
        
        try:
            # Test ChromaDB first
            self.test_chromadb_collections()
            
            # Test semantic search patterns
            self.test_semantic_search_patterns()
            
            # Test all graph relationship methods
            self.test_find_companies_by_investor()
            self.test_find_companies_by_industry()
            self.test_find_investors_by_industry()
            self.test_find_company_network()
            self.test_find_companies_by_year_range()
            self.test_get_most_active_investors()
            
            # Test full RAG pipeline
            self.test_full_rag_pipeline()
            
            logger.info("=" * 80)
            logger.info("ALL TESTS COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            
        except Exception as e:
            logger.error("=" * 80)
            logger.error(f"CRITICAL ERROR DURING TESTING: {e}")
            logger.exception(e)
            logger.error("=" * 80)
        
        finally:
            try:
                self.graph_client.close()
                logger.info(f"Graph client connection closed.")
            except Exception as e:
                logger.error(f"Error closing graph client: {e}")
            
            print(f"\n🎯 Testing completed!")
            print(f"📝 Detailed results saved to: {log_filename}")
            print(f"📊 Check the log file for comprehensive relationship testing results")

def main():
    """Main function to run all relationship tests"""
    print("🚀 Starting Comprehensive Graph Relationship Testing...")
    print(f"📝 Results will be logged to: graph_relationships_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    tester = ComprehensiveGraphTester()
    tester.run_all_tests()

if __name__ == "__main__":
    main()
