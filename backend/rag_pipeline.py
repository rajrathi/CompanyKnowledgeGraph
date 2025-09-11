"""
GraphRAG Pipeline
Orchestrates the complete GraphRAG workflow: semantic retrieval → graph expansion → LLM response.
"""

import logging
from typing import Dict, List, Any, Optional
from graph_client import GremlinGraphClient
from embedding_client import GeminiEmbeddingClient, GeminiLLMClient

logger = logging.getLogger(__name__)

class GraphRAGPipeline:
    """
    Main pipeline that orchestrates GraphRAG operations
    """
    
    def __init__(self, 
                 graph_client: GremlinGraphClient,
                 embedding_client: GeminiEmbeddingClient,
                 llm_client: GeminiLLMClient):
        """
        Initialize GraphRAG pipeline
        
        Args:
            graph_client: Gremlin graph database client
            embedding_client: Gemini embedding client with ChromaDB
            llm_client: Gemini LLM client
        """
        self.graph_client = graph_client
        self.embedding_client = embedding_client
        self.llm_client = llm_client
        
        logger.info("GraphRAG pipeline initialized")
    
    def process_query(self, query: str, top_k: int = 10) -> Dict[str, Any]:
        """
        Process a natural language query using GraphRAG
        
        Args:
            query: User's natural language query
            top_k: Number of top results to retrieve
            
        Returns:
            Dictionary containing the complete response
        """
        try:
            # Step 1: Extract query intent and entities
            logger.info(f"Processing query: {query}")
            intent_analysis = self.llm_client.extract_query_intent(query)
            
            # Step 2: Semantic retrieval using embeddings
            semantic_results = self.embedding_client.semantic_search(
                query=query,
                entity_types=intent_analysis.get('entity_types', ['companies']),
                top_k=top_k
            )
            
            # Step 3: Graph expansion - get graph context for retrieved entities
            graph_context = self._expand_graph_context(semantic_results, intent_analysis)
            
            # Step 4: Construct context package
            context_package = self._build_context_package(
                query=query,
                semantic_results=semantic_results,
                graph_context=graph_context,
                intent_analysis=intent_analysis
            )
            
            # Step 5: Generate LLM response (using template for now to avoid hanging)
            # TODO: Fix LLM hanging issue and re-enable actual generation
            
            # Create a template-based response using the graph context
            if graph_context['companies']:
                companies_list = []
                for company in graph_context['companies']:
                    company_info = f"**{company.get('name', 'Unknown')}**"
                    if company.get('founded_year'):
                        company_info += f" (Founded: {company['founded_year']})"
                    if company.get('headquarters'):
                        company_info += f", Headquarters: {company['headquarters']}"
                    if company.get('description'):
                        company_info += f"\\n  - {company['description']}"
                    companies_list.append(company_info)
                
                investor_name = intent_analysis.get('entities', ['the investor'])[0] if intent_analysis.get('entities') else 'the investor'
                
                llm_response = f"""Based on the knowledge graph data, {investor_name} has invested in the following companies:

{chr(10).join(f"{i+1}. {company}" for i, company in enumerate(companies_list))}

Total companies found: {len(companies_list)}"""
            else:
                llm_response = f"I couldn't find any investment information for the specified query. The graph may not contain this data or the entity names might not match exactly."
            
            # Step 6: Compile final response
            final_response = {
                'query': query,
                'intent_analysis': intent_analysis,
                'semantic_results': semantic_results,
                'graph_context': graph_context,
                'llm_response': llm_response,
                'context_package': context_package
            }
            
            logger.info("Query processed successfully")
            return final_response
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                'query': query,
                'error': str(e),
                'llm_response': "I encountered an error while processing your query. Please try again."
            }
    
    def _expand_graph_context(self, semantic_results: Dict[str, List[Dict]], intent_analysis: Dict) -> Dict[str, Any]:
        """
        Expand context using graph relationships
        
        Args:
            semantic_results: Results from semantic search
            intent_analysis: Extracted intent and entities
            
        Returns:
            Expanded graph context
        """
        graph_context = {
            'companies': [],
            'founders': [],
            'investors': [],
            'industries': [],
            'relationships': []
        }
        
        try:
            # Process companies from semantic results
            if 'companies' in semantic_results:
                for company_result in semantic_results['companies'][:5]:  # Limit to top 5
                    company_name = company_result['metadata'].get('name', '').strip()
                    
                    # Skip companies with empty names
                    if not company_name:
                        logger.warning(f"Skipping company with empty name: {company_result['metadata']}")
                        continue
                    
                    # Get full network for this company
                    company_network = self.graph_client.find_company_network(company_name)
                    
                    if company_network:
                        graph_context['companies'].append(company_network['company'])
                        graph_context['founders'].extend(company_network['founders'])
                        graph_context['investors'].extend(company_network['investors'])
                        graph_context['industries'].extend(company_network['industries'])
                        
                        # Add relationship information
                        self._add_relationship_info(graph_context, company_network)
            
            # Handle specific query patterns
            intent = intent_analysis.get('intent', '')
            filters = intent_analysis.get('filters', {})
            entities = intent_analysis.get('entities', [])
            
            # Handle investor-related queries (including finding companies by investor)
            if ('investor' in intent.lower() or 'investment' in intent.lower() or 
                'find_companies' in intent.lower() or 'find_investors' in intent.lower() or
                any('invest' in str(entity).lower() for entity in entities)):
                self._expand_investor_context(graph_context, semantic_results, filters, entities, intent)
            
            if 'industry' in intent.lower():
                self._expand_industry_context(graph_context, semantic_results, filters)
            
            if 'year' in intent.lower() or filters.get('year_range'):
                self._expand_temporal_context(graph_context, filters)
            
            # Remove duplicates
            self._deduplicate_context(graph_context)
            
        except Exception as e:
            logger.error(f"Error expanding graph context: {e}")
        
        return graph_context
    
    def _expand_investor_context(self, graph_context: Dict, semantic_results: Dict, filters: Dict, entities: List, intent: str):
        """Expand context for investor-related queries"""
        try:
            # Check if we're looking for companies invested by a specific investor
            # e.g., "What companies did Microsoft invest in?"
            if 'find_investors' in intent or 'invested' in intent.lower():
                for entity in entities:
                    # Try to find companies this entity (as investor) invested in
                    companies = self.graph_client.find_companies_by_investor(entity)
                    if companies:
                        logger.info(f"Found {len(companies)} companies invested by {entity}")
                        graph_context['companies'].extend(companies)
                        
                        # Also add the investor info
                        investor_nodes = self.graph_client.g.V().hasLabel('Investor').has('name', entity).valueMap(True).toList()
                        if investor_nodes:
                            formatted_investor = self.graph_client._format_vertex_result(investor_nodes[0])
                            graph_context['investors'].append(formatted_investor)
            
            # If investors were found in semantic search, find their investments
            if 'investors' in semantic_results:
                for investor_result in semantic_results['investors'][:3]:
                    investor_name = investor_result['metadata']['name']
                    
                    # Find all companies this investor invested in
                    companies = self.graph_client.find_companies_by_investor(investor_name)
                    if companies:
                        logger.info(f"Found {len(companies)} companies invested by {investor_name}")
                        graph_context['companies'].extend(companies)
            
            # If looking for investors in a specific industry
            if filters.get('industry'):
                investors = self.graph_client.find_investors_by_industry(filters['industry'])
                graph_context['investors'].extend(investors)
                
        except Exception as e:
            logger.error(f"Error expanding investor context: {e}")
    
    def _expand_industry_context(self, graph_context: Dict, semantic_results: Dict, filters: Dict):
        """Expand context for industry-related queries"""
        try:
            # If industries were found in semantic search
            if 'industries' in semantic_results:
                for industry_result in semantic_results['industries'][:2]:
                    industry_name = industry_result['metadata']['name']
                    
                    # Find all companies in this industry
                    companies = self.graph_client.find_companies_by_industry(industry_name)
                    graph_context['companies'].extend(companies)
                    
                    # Find investors in this industry
                    investors = self.graph_client.find_investors_by_industry(industry_name)
                    graph_context['investors'].extend(investors)
                    
        except Exception as e:
            logger.error(f"Error expanding industry context: {e}")
    
    def _expand_temporal_context(self, graph_context: Dict, filters: Dict):
        """Expand context for time-based queries"""
        try:
            year_range = filters.get('year_range')
            if year_range and len(year_range) == 2:
                start_year, end_year = year_range
                companies = self.graph_client.find_companies_by_year_range(start_year, end_year)
                graph_context['companies'].extend(companies)
                
        except Exception as e:
            logger.error(f"Error expanding temporal context: {e}")
    
    def _add_relationship_info(self, graph_context: Dict, company_network: Dict):
        """Add relationship information to context"""
        try:
            company_name = company_network['company']['name']
            
            # Add founder relationships
            for founder in company_network['founders']:
                graph_context['relationships'].append({
                    'type': 'founded',
                    'source': founder['name'],
                    'target': company_name,
                    'source_type': 'founder',
                    'target_type': 'company'
                })
            
            # Add investor relationships
            for investor in company_network['investors']:
                graph_context['relationships'].append({
                    'type': 'invested_in',
                    'source': investor['name'],
                    'target': company_name,
                    'source_type': 'investor',
                    'target_type': 'company'
                })
            
            # Add industry relationships
            for industry in company_network['industries']:
                graph_context['relationships'].append({
                    'type': 'in_industry',
                    'source': company_name,
                    'target': industry['name'],
                    'source_type': 'company',
                    'target_type': 'industry'
                })
                
        except Exception as e:
            logger.error(f"Error adding relationship info: {e}")
    
    def _deduplicate_context(self, graph_context: Dict):
        """Remove duplicate entities from context"""
        try:
            for entity_type in ['companies', 'founders', 'investors', 'industries']:
                entities = graph_context[entity_type]
                seen_names = set()
                deduplicated = []
                
                for entity in entities:
                    name = entity.get('name', '')
                    if name and name not in seen_names:
                        seen_names.add(name)
                        deduplicated.append(entity)
                
                graph_context[entity_type] = deduplicated
                
        except Exception as e:
            logger.error(f"Error deduplicating context: {e}")
    
    def _build_context_package(self, query: str, semantic_results: Dict, 
                             graph_context: Dict, intent_analysis: Dict) -> str:
        """
        Build a comprehensive context package for the LLM
        
        Args:
            query: Original user query
            semantic_results: Results from semantic search
            graph_context: Expanded graph context
            intent_analysis: Intent analysis results
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        # Add query context
        context_parts.append(f"Query: {query}")
        context_parts.append(f"Intent: {intent_analysis.get('intent', 'search')}")
        context_parts.append("")
        
        # Add company information
        if graph_context['companies']:
            context_parts.append("COMPANIES:")
            for company in graph_context['companies'][:10]:  # Limit to avoid token overflow
                company_info = f"- {company.get('name', 'Unknown')}"
                if company.get('founded_year'):
                    company_info += f" (Founded: {company['founded_year']})"
                if company.get('headquarters'):
                    company_info += f", HQ: {company['headquarters']}"
                if company.get('description'):
                    company_info += f"\n  Description: {company['description'][:200]}..."
                context_parts.append(company_info)
            context_parts.append("")
        
        # Add founder information
        if graph_context['founders']:
            context_parts.append("FOUNDERS:")
            for founder in graph_context['founders'][:10]:
                context_parts.append(f"- {founder.get('name', 'Unknown')}")
            context_parts.append("")
        
        # Add investor information
        if graph_context['investors']:
            context_parts.append("INVESTORS:")
            for investor in graph_context['investors'][:10]:
                context_parts.append(f"- {investor.get('name', 'Unknown')}")
            context_parts.append("")
        
        # Add industry information
        if graph_context['industries']:
            context_parts.append("INDUSTRIES:")
            for industry in graph_context['industries'][:5]:
                context_parts.append(f"- {industry.get('name', 'Unknown')}")
            context_parts.append("")
        
        # Add relationships
        if graph_context['relationships']:
            context_parts.append("RELATIONSHIPS:")
            relationship_counts = {}
            for rel in graph_context['relationships']:
                rel_key = f"{rel['source']} → {rel['type']} → {rel['target']}"
                relationship_counts[rel_key] = relationship_counts.get(rel_key, 0) + 1
            
            for rel_desc, count in list(relationship_counts.items())[:20]:  # Limit relationships
                context_parts.append(f"- {rel_desc}")
            context_parts.append("")
        
        # Add semantic search relevance
        if semantic_results:
            context_parts.append("SEMANTIC RELEVANCE SCORES:")
            for entity_type, results in semantic_results.items():
                if results:
                    top_result = results[0]
                    score = top_result.get('similarity_score', 0)
                    name = top_result.get('metadata', {}).get('name', 'Unknown')
                    context_parts.append(f"- {entity_type.title()}: {name} (relevance: {score:.3f})")
        
        return "\n".join(context_parts)
    
    def get_company_suggestions(self, partial_name: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Get company name suggestions for autocomplete"""
        try:
            # Use semantic search to find similar company names
            results = self.embedding_client.semantic_search(
                query=partial_name,
                entity_types=['companies'],
                top_k=limit
            )
            
            suggestions = []
            if 'companies' in results:
                for result in results['companies']:
                    suggestions.append({
                        'name': result['metadata']['name'],
                        'industry': result['metadata'].get('industry', ''),
                        'headquarters': result['metadata'].get('headquarters', ''),
                        'similarity_score': result.get('similarity_score', 0)
                    })
            
            return suggestions
            
        except Exception as e:
            logger.error(f"Error getting company suggestions: {e}")
            return []
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get overall statistics about the knowledge graph"""
        try:
            # Get collection statistics from ChromaDB
            chroma_stats = self.embedding_client.get_collection_stats()
            
            # Get most active investors
            top_investors = self.graph_client.get_most_active_investors(limit=5)
            
            return {
                'embedding_stats': chroma_stats,
                'top_investors': top_investors,
                'total_entities': sum(chroma_stats.values())
            }
            
        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            return {}
