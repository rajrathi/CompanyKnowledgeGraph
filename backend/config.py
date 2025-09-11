"""
Configuration utilities for the GraphRAG application
"""

import os
from typing import Dict, Any
from dataclasses import dataclass

@dataclass
class GraphRAGConfig:
    """Configuration class for GraphRAG application"""
    
    # API Configuration
    google_api_key: str
    gremlin_endpoint: str = "ws://localhost:8182/gremlin"
    chroma_db_path: str = "../chroma_db"
    
    # Model Configuration
    embedding_model: str = "models/embedding-001"
    llm_model: str = "gemini-2.5-flash"
    
    # Search Configuration
    default_top_k: int = 10
    max_top_k: int = 50
    max_entities_per_query: int = 50
    max_graph_expansion_depth: int = 3
    
    # API Server Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 1
    
    # Logging Configuration
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    @classmethod
    def from_env(cls) -> 'GraphRAGConfig':
        """Create configuration from environment variables"""
        return cls(
            google_api_key=os.getenv("GOOGLE_API_KEY", ""),
            gremlin_endpoint=os.getenv("GREMLIN_ENDPOINT", "ws://localhost:8182/gremlin"),
            chroma_db_path=os.getenv("CHROMA_DB_PATH", "../chroma_db"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "models/embedding-001"),
            llm_model=os.getenv("LLM_MODEL", "gemini-1.5-flash"),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "10")),
            max_top_k=int(os.getenv("MAX_TOP_K", "50")),
            max_entities_per_query=int(os.getenv("MAX_ENTITIES_PER_QUERY", "50")),
            max_graph_expansion_depth=int(os.getenv("MAX_GRAPH_EXPANSION_DEPTH", "3")),
            api_host=os.getenv("API_HOST", "0.0.0.0"),
            api_port=int(os.getenv("API_PORT", "8000")),
            api_workers=int(os.getenv("API_WORKERS", "1")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            log_format=os.getenv("LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
    
    def validate(self) -> bool:
        """Validate configuration"""
        if not self.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required")
        
        if self.default_top_k > self.max_top_k:
            raise ValueError("default_top_k cannot be greater than max_top_k")
        
        return True
