"""
FastAPI Backend Server
Main API server that provides endpoints for GraphRAG operations.
"""

import os
import logging
from typing import Dict, List, Any, Optional
from contextlib import asynccontextmanager
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from graph_client import GremlinGraphClient
from embedding_client import GeminiEmbeddingClient, GeminiLLMClient
from rag_pipeline import GraphRAGPipeline

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for clients
graph_client = None
embedding_client = None
llm_client = None
rag_pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources"""
    global graph_client, embedding_client, llm_client, rag_pipeline
    
    try:
        # Initialize clients
        logger.info("Initializing GraphRAG clients...")
        
        # Check for required environment variables
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            raise ValueError("GOOGLE_API_KEY environment variable is required")
        
        gremlin_endpoint = os.getenv("GREMLIN_ENDPOINT", "ws://localhost:8182/gremlin")
        chroma_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
        
        # Initialize clients
        graph_client = GremlinGraphClient(endpoint=gremlin_endpoint)
        embedding_client = GeminiEmbeddingClient(api_key=google_api_key, chroma_path=chroma_path)
        llm_client = GeminiLLMClient(api_key=google_api_key)
        
        # Initialize pipeline
        rag_pipeline = GraphRAGPipeline(
            graph_client=graph_client,
            embedding_client=embedding_client,
            llm_client=llm_client
        )
        
        logger.info("GraphRAG backend initialized successfully")
        
        yield
        
    except Exception as e:
        logger.error(f"Error initializing GraphRAG backend: {e}")
        raise
    finally:
        # Cleanup
        if graph_client:
            graph_client.close()
        logger.info("GraphRAG backend cleanup completed")

# Create FastAPI app
app = FastAPI(
    title="GraphRAG Company Knowledge API",
    description="API for querying company knowledge graph using GraphRAG",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 10

class QueryResponse(BaseModel):
    query: str
    intent_analysis: Dict[str, Any]
    semantic_results: Dict[str, List[Dict[str, Any]]]
    graph_context: Dict[str, Any]
    llm_response: str
    processing_time: Optional[float] = None

class CompanyNetwork(BaseModel):
    company: Dict[str, Any]
    founders: List[Dict[str, Any]]
    investors: List[Dict[str, Any]]
    industries: List[Dict[str, Any]]
    parent_companies: List[Dict[str, Any]]

class SearchResults(BaseModel):
    companies: List[Dict[str, Any]]
    total_count: int
    query: str

# API Endpoints

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "GraphRAG Company Knowledge API",
        "status": "healthy",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    try:
        # Check if clients are initialized
        if not all([graph_client, embedding_client, llm_client, rag_pipeline]):
            raise HTTPException(status_code=503, detail="Services not initialized")
        
        # Get basic statistics
        stats = rag_pipeline.get_statistics()
        
        return {
            "status": "healthy",
            "services": {
                "graph_database": "connected",
                "embedding_service": "connected",
                "llm_service": "connected"
            },
            "statistics": stats
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    Process a natural language query using GraphRAG
    """
    try:
        import time
        start_time = time.time()
        
        # Process the query
        result = rag_pipeline.process_query(
            query=request.query,
            top_k=request.top_k
        )
        
        processing_time = time.time() - start_time
        
        # Handle errors
        if 'error' in result:
            raise HTTPException(status_code=500, detail=result['error'])
        
        response = QueryResponse(
            query=result['query'],
            intent_analysis=result.get('intent_analysis', {}),
            semantic_results=result.get('semantic_results', {}),
            graph_context=result.get('graph_context', {}),
            llm_response=result.get('llm_response', ''),
            processing_time=processing_time
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

@app.get("/companies/{company_name}/network", response_model=CompanyNetwork)
async def get_company_network(company_name: str):
    """
    Get the complete network for a specific company
    """
    try:
        network = graph_client.find_company_network(company_name)
        
        if not network:
            raise HTTPException(status_code=404, detail=f"Company '{company_name}' not found")
        
        return CompanyNetwork(**network)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting company network: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get company network: {str(e)}")

@app.get("/companies/by-investor/{investor_name}", response_model=SearchResults)
async def get_companies_by_investor(investor_name: str):
    """
    Find all companies invested in by a specific investor
    """
    try:
        companies = graph_client.find_companies_by_investor(investor_name)
        
        return SearchResults(
            companies=companies,
            total_count=len(companies),
            query=f"Companies invested in by {investor_name}"
        )
        
    except Exception as e:
        logger.error(f"Error finding companies by investor: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.get("/companies/by-industry/{industry_name}", response_model=SearchResults)
async def get_companies_by_industry(industry_name: str):
    """
    Find all companies in a specific industry
    """
    try:
        companies = graph_client.find_companies_by_industry(industry_name)
        
        return SearchResults(
            companies=companies,
            total_count=len(companies),
            query=f"Companies in {industry_name} industry"
        )
        
    except Exception as e:
        logger.error(f"Error finding companies by industry: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.get("/companies/by-year-range")
async def get_companies_by_year_range(
    start_year: int = Query(..., description="Start year (inclusive)"),
    end_year: int = Query(..., description="End year (inclusive)")
):
    """
    Find companies founded within a year range
    """
    try:
        if start_year > end_year:
            raise HTTPException(status_code=400, detail="Start year must be <= end year")
        
        companies = graph_client.find_companies_by_year_range(start_year, end_year)
        
        return SearchResults(
            companies=companies,
            total_count=len(companies),
            query=f"Companies founded between {start_year} and {end_year}"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error finding companies by year range: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.get("/investors/most-active")
async def get_most_active_investors(limit: int = Query(10, ge=1, le=50)):
    """
    Get the most active investors by number of investments
    """
    try:
        investors = graph_client.get_most_active_investors(limit=limit)
        
        return {
            "investors": investors,
            "total_count": len(investors),
            "query": f"Top {limit} most active investors"
        }
        
    except Exception as e:
        logger.error(f"Error getting most active investors: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.get("/companies/suggestions")
async def get_company_suggestions(
    partial_name: str = Query(..., min_length=1, description="Partial company name"),
    limit: int = Query(5, ge=1, le=20)
):
    """
    Get company name suggestions for autocomplete
    """
    try:
        suggestions = rag_pipeline.get_company_suggestions(partial_name, limit=limit)
        
        return {
            "suggestions": suggestions,
            "query": partial_name
        }
        
    except Exception as e:
        logger.error(f"Error getting company suggestions: {e}")
        raise HTTPException(status_code=500, detail=f"Suggestions failed: {str(e)}")

@app.get("/search/semantic")
async def semantic_search(
    query: str = Query(..., min_length=1, description="Search query"),
    entity_types: List[str] = Query(default=["companies"], description="Entity types to search"),
    top_k: int = Query(10, ge=1, le=50, description="Number of results per entity type")
):
    """
    Perform semantic search across entity collections
    """
    try:
        valid_entity_types = ['companies', 'founders', 'investors', 'industries']
        entity_types = [et for et in entity_types if et in valid_entity_types]
        
        if not entity_types:
            entity_types = ['companies']
        
        results = embedding_client.semantic_search(
            query=query,
            entity_types=entity_types,
            top_k=top_k
        )
        
        return {
            "results": results,
            "query": query,
            "entity_types": entity_types
        }
        
    except Exception as e:
        logger.error(f"Error in semantic search: {e}")
        raise HTTPException(status_code=500, detail=f"Semantic search failed: {str(e)}")

@app.get("/statistics")
async def get_statistics():
    """
    Get overall statistics about the knowledge graph
    """
    try:
        stats = rag_pipeline.get_statistics()
        return stats
        
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail=f"Statistics retrieval failed: {str(e)}")

# Development server
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
