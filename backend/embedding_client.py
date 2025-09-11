"""
Embedding Client for Google Gemini
Handles text embeddings and vector storage using ChromaDB.

Note: Uses the new google-genai package (replaces deprecated google-generativeai)
"""

import os
import logging
from typing import List, Dict, Any, Optional, Tuple
import google.genai as genai
from google.genai import types
import chromadb
from chromadb.config import Settings
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

class GeminiEmbeddingClient:
    """
    Client for generating embeddings using Google Gemini and storing in ChromaDB
    """
    
    def __init__(self, api_key: str = None, chroma_path: str = "../chroma_db"):
        """
        Initialize Gemini embedding client
        
        Args:
            api_key: Google API key for Gemini
            chroma_path: Path to ChromaDB storage
        """
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Google API key is required. Set GOOGLE_API_KEY environment variable.")
        
        # Configure Gemini client
        self.client = genai.Client(api_key=self.api_key)
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.collections = {}
        
        # Create collections for different entity types
        self._initialize_collections()
        
        logger.info("Gemini embedding client initialized")
    
    def _initialize_collections(self):
        """Initialize ChromaDB collections for different entity types"""
        collection_names = ['companies', 'founders', 'investors', 'industries']
        
        for name in collection_names:
            try:
                collection = self.chroma_client.get_or_create_collection(
                    name=name,
                    metadata={"hnsw:space": "cosine"}  # Use cosine similarity
                )
                self.collections[name] = collection
                logger.info(f"Initialized collection: {name}")
            except Exception as e:
                logger.error(f"Error initializing collection {name}: {e}")
                raise

    def generate_embedding(self, text: str, model: str = "gemini-embedding-001", query: Optional[bool] = False) -> List[float]:
        """
        Generate embedding for a text using Gemini
        
        Args:
            text: Input text to embed
            model: Gemini embedding model to use
            
        Returns:
            List of embedding values
        """
        try:
            if not text or not text.strip():
                # Return zero vector for empty text
                return [0.0] * 3072  # Gemini gemini-embedding-001 dimension
            
            if query:
                config = types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
            else:
                config = types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")

            result = self.client.models.embed_content(
                model=model,
                contents=text,
                config=config
            )
            
            # Access embedding values from the response object correctly
            # result.embeddings is a list of ContentEmbedding objects
            # We need to get the values from the first embedding
            return result.embeddings[0].values
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            # Return zero vector on error
            return [0.0] * 3072
    
    def add_company_embedding(self, company_id: str, company_data: Dict[str, Any]):
        """
        Add company embedding to ChromaDB
        
        Args:
            company_id: Unique company identifier
            company_data: Company information dictionary
        """
        try:
            # Get company name - try different field names
            company_name = (company_data.get('name') or 
                          company_data.get('company') or 
                          company_data.get('company_name') or 
                          'Unknown Company')
            
            # Combine relevant text fields for embedding
            text_content = f"""
            Company: {company_name}
            Industry: {company_data.get('industry', '')}
            Description: {company_data.get('description', '')}
            Headquarters: {company_data.get('headquarters', '')}
            Founded: {company_data.get('founded_year', '')}
            """
            
            embedding = self.generate_embedding(text_content.strip())
            
            self.collections['companies'].add(
                ids=[company_id],
                embeddings=[embedding],
                metadatas=[{
                    'name': company_name,  # Use the extracted name
                    'industry': company_data.get('industry', ''),
                    'headquarters': company_data.get('headquarters', ''),
                    'founded_year': str(company_data.get('founded_year', '')),
                    'description': company_data.get('description', '')
                }],
                documents=[text_content.strip()]
            )
            
            logger.debug(f"Added company embedding: {company_name}")
        except Exception as e:
            logger.error(f"Error adding company embedding: {e}")
    
    def add_founder_embedding(self, founder_id: str, founder_name: str, associated_companies: List[str] = None):
        """Add founder embedding to ChromaDB"""
        try:
            companies_text = ", ".join(associated_companies) if associated_companies else ""
            text_content = f"Founder: {founder_name}. Founded companies: {companies_text}"
            
            embedding = self.generate_embedding(text_content)
            
            self.collections['founders'].add(
                ids=[founder_id],
                embeddings=[embedding],
                metadatas=[{
                    'name': founder_name,
                    'companies': companies_text
                }],
                documents=[text_content]
            )
            
            logger.debug(f"Added founder embedding: {founder_name}")
        except Exception as e:
            logger.error(f"Error adding founder embedding: {e}")
    
    def add_investor_embedding(self, investor_id: str, investor_name: str, investment_focus: str = ""):
        """Add investor embedding to ChromaDB"""
        try:
            text_content = f"Investor: {investor_name}. Investment focus: {investment_focus}"
            
            embedding = self.generate_embedding(text_content)
            
            self.collections['investors'].add(
                ids=[investor_id],
                embeddings=[embedding],
                metadatas=[{
                    'name': investor_name,
                    'focus': investment_focus
                }],
                documents=[text_content]
            )
            
            logger.debug(f"Added investor embedding: {investor_name}")
        except Exception as e:
            logger.error(f"Error adding investor embedding: {e}")
    
    def add_industry_embedding(self, industry_id: str, industry_name: str, description: str = ""):
        """Add industry embedding to ChromaDB"""
        try:
            text_content = f"Industry: {industry_name}. {description}"
            
            embedding = self.generate_embedding(text_content)
            
            self.collections['industries'].add(
                ids=[industry_id],
                embeddings=[embedding],
                metadatas=[{
                    'name': industry_name,
                    'description': description
                }],
                documents=[text_content]
            )
            
            logger.debug(f"Added industry embedding: {industry_name}")
        except Exception as e:
            logger.error(f"Error adding industry embedding: {e}")
    
    def semantic_search(self, query: str, entity_types: List[str] = None, top_k: int = 10) -> Dict[str, List[Dict[str, Any]]]:
        """
        Perform semantic search across entity collections
        
        Args:
            query: Search query
            entity_types: List of entity types to search (companies, founders, investors, industries)
            top_k: Number of top results to return per entity type
            
        Returns:
            Dictionary with entity types as keys and search results as values
        """
        if entity_types is None:
            entity_types = ['companies', 'founders', 'investors', 'industries']
        
        query_embedding = self.generate_embedding(text=query, query=True)
        results = {}
        
        for entity_type in entity_types:
            if entity_type not in self.collections:
                continue
            
            try:
                search_results = self.collections[entity_type].query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    include=['metadatas', 'documents', 'distances']
                )
                
                # Format results
                formatted_results = []
                if search_results['ids']:
                    for i, id_ in enumerate(search_results['ids'][0]):
                        result = {
                            'id': id_,
                            'metadata': search_results['metadatas'][0][i],
                            'document': search_results['documents'][0][i],
                            'similarity_score': 1 - search_results['distances'][0][i]  # Convert distance to similarity
                        }
                        formatted_results.append(result)
                
                results[entity_type] = formatted_results
                logger.debug(f"Found {len(formatted_results)} results for {entity_type}")
                
            except Exception as e:
                logger.error(f"Error searching {entity_type}: {e}")
                results[entity_type] = []
        
        return results
    
    def find_similar_companies(self, company_name: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Find companies similar to a given company"""
        try:
            # Get the target company's embedding
            company_results = self.collections['companies'].get(
                where={"name": company_name},
                include=['embeddings', 'metadatas', 'documents']
            )
            
            if not company_results['ids']:
                logger.warning(f"Company not found: {company_name}")
                return []
            
            company_embedding = company_results['embeddings'][0]
            
            # Search for similar companies
            similar_results = self.collections['companies'].query(
                query_embeddings=[company_embedding],
                n_results=top_k + 1,  # +1 to exclude the query company itself
                include=['metadatas', 'documents', 'distances']
            )
            
            # Format and filter out the query company
            formatted_results = []
            for i, id_ in enumerate(similar_results['ids'][0]):
                metadata = similar_results['metadatas'][0][i]
                if metadata['name'] != company_name:  # Exclude the query company
                    result = {
                        'id': id_,
                        'metadata': metadata,
                        'document': similar_results['documents'][0][i],
                        'similarity_score': 1 - similar_results['distances'][0][i]
                    }
                    formatted_results.append(result)
            
            return formatted_results[:top_k]  # Return only top_k results
            
        except Exception as e:
            logger.error(f"Error finding similar companies: {e}")
            return []
    
    def get_collection_stats(self) -> Dict[str, int]:
        """Get statistics about all collections"""
        stats = {}
        for name, collection in self.collections.items():
            try:
                count = collection.count()
                stats[name] = count
            except Exception as e:
                logger.error(f"Error getting stats for {name}: {e}")
                stats[name] = 0
        
        return stats
    
    def clear_collections(self):
        """Clear all collections"""
        for name, collection in self.collections.items():
            try:
                # Delete and recreate collection
                self.chroma_client.delete_collection(name)
                self.collections[name] = self.chroma_client.create_collection(
                    name=name,
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info(f"Cleared collection: {name}")
            except Exception as e:
                logger.error(f"Error clearing collection {name}: {e}")


class GeminiLLMClient:
    """
    Client for generating text using Google Gemini LLM
    """
    
    def __init__(self, api_key: str = None):
        """
        Initialize Gemini LLM client
        
        Args:
            api_key: Google API key for Gemini
        """
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Google API key is required. Set GOOGLE_API_KEY environment variable.")
        
        self.client = genai.Client(api_key=self.api_key)
        
        logger.info("Gemini LLM client initialized")
    
    def generate_response(self, query: str, context: str, max_tokens: int = 1000) -> str:
        """
        Generate a response using Gemini LLM with provided context
        
        Args:
            query: User query
            context: Retrieved context from graph and vector search
            max_tokens: Maximum tokens in response
            
        Returns:
            Generated response
        """
        try:
            prompt = f"""
            You are an expert assistant for a company knowledge graph. Use the provided context to answer the user's question accurately and comprehensively.

            Context:
            {context}

            User Question: {query}

            Instructions:
            - Provide a detailed, accurate answer based on the context
            - If the context doesn't contain enough information, say so clearly
            - Include specific company names, investors, and other relevant details
            - Structure your response clearly with bullet points or sections when appropriate
            - Be concise but comprehensive

            Answer:
            """
            
            response = self.client.models.generate_content(
                model='gemini-1.5-flash',
                contents=prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.3,  # Lower temperature for more factual responses
                )
            )
            
            return response.text
            
        except Exception as e:
            logger.error(f"Error generating LLM response: {e}")
            return f"Sorry, I encountered an error while generating the response: {str(e)}"
    
    def extract_query_intent(self, query: str) -> Dict[str, Any]:
        """
        Extract intent and entities from user query
        
        Args:
            query: User query
            
        Returns:
            Dictionary with extracted intent and entities
        """
        try:
            prompt = f"""
            Analyze the following query and extract information. Be very specific about entity names.

            Query: "{query}"

            Extract:
            1. Intent: What is the user trying to do?
               - find_companies: Finding specific companies
               - find_investors: Finding investors or investment info
               - find_founders: Finding company founders
               - compare_companies: Comparing companies
               - get_statistics: Getting stats/numbers
               - relationship: Finding relationships between entities

            2. Entity Types: What types of entities are mentioned?
               Options: companies, founders, investors, industries

            3. Specific Entities: Extract EXACT names mentioned in the query
               - Look for proper nouns (Microsoft, Google, OpenAI, etc.)
               - Extract company names, people names, investor names

            4. Query Type: search, comparison, statistics, or relationship

            5. Filters: Any constraints mentioned (years, locations, industries)

            Return ONLY valid JSON:
            {{
                "intent": "find_investors",
                "entity_types": ["investors", "companies"],
                "entities": ["Microsoft"],
                "filters": {{}},
                "query_type": "relationship"
            }}
            """
            
            response = self.client.models.generate_content(
                model='gemini-2.0-flash-exp',
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1)
            )
            
            # Try to parse JSON response
            import json
            import re
            
            # Extract JSON from response
            response_text = response.text.strip()
            
            # Try to find JSON block
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                try:
                    result = json.loads(json_str)
                    
                    # Validate and fix the result
                    if not result.get('entities'):
                        # Try to extract entities from the original query
                        entities = self._extract_entities_fallback(query)
                        result['entities'] = entities
                    
                    # Fix entity types based on intent
                    if 'invest' in query.lower() and 'investors' not in result.get('entity_types', []):
                        result['entity_types'].append('investors')
                    
                    return result
                except json.JSONDecodeError as e:
                    logger.warning(f"JSON decode error: {e}, falling back")
            
            # Fallback to manual parsing
            return self._extract_entities_fallback(query)
            
        except Exception as e:
            logger.error(f"Error extracting query intent: {e}")
            return self._extract_entities_fallback(query)

    def _extract_entities_fallback(self, query: str) -> Dict[str, Any]:
        """Fallback entity extraction using simple pattern matching"""
        query_lower = query.lower()
        
        # Common entity patterns
        entities = []
        
        # Look for known entities
        known_entities = [
            'microsoft', 'google', 'amazon', 'apple', 'meta', 'facebook',
            'openai', 'anthropic', 'nvidia', 'tesla', 'uber', 'airbnb',
            'andreessen horowitz', 'sequoia', 'accel', 'kleiner perkins'
        ]
        
        for entity in known_entities:
            if entity in query_lower:
                entities.append(entity.title())
        
        # Determine intent and entity types
        intent = "search"
        entity_types = ["companies"]
        query_type = "search"
        
        if any(word in query_lower for word in ['invest', 'investor', 'investment']):
            intent = "find_investors"
            entity_types = ["investors", "companies"]
            query_type = "relationship"
        
        return {
            "intent": intent,
            "entity_types": entity_types,
            "entities": entities,
            "filters": {},
            "query_type": query_type
        }
