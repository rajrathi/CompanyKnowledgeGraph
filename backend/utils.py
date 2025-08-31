"""
Utility functions for the GraphRAG application
"""

import logging
import time
import functools
from typing import Any, Callable, Dict, List
import json

def setup_logging(log_level: str = "INFO", log_format: str = None) -> logging.Logger:
    """Setup logging configuration"""
    if log_format is None:
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("graphrag.log")
        ]
    )
    
    return logging.getLogger(__name__)

def timer(func: Callable) -> Callable:
    """Decorator to time function execution"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        logger = logging.getLogger(func.__module__)
        logger.debug(f"{func.__name__} executed in {end_time - start_time:.4f} seconds")
        
        return result
    return wrapper

def safe_json_loads(json_string: str, default: Any = None) -> Any:
    """Safely load JSON with fallback"""
    try:
        return json.loads(json_string)
    except (json.JSONDecodeError, TypeError):
        return default

def safe_get_nested(data: Dict, keys: List[str], default: Any = None) -> Any:
    """Safely get nested dictionary value"""
    try:
        for key in keys:
            data = data[key]
        return data
    except (KeyError, TypeError):
        return default

def clean_text(text: str) -> str:
    """Clean and normalize text"""
    if not text:
        return ""
    
    # Remove extra whitespace
    text = " ".join(text.split())
    
    # Remove special characters that might interfere with processing
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    
    return text.strip()

def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """Truncate text to maximum length"""
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix

def format_entities_for_display(entities: List[Dict], max_display: int = 10) -> str:
    """Format entities for display in context"""
    if not entities:
        return "None"
    
    formatted = []
    for entity in entities[:max_display]:
        name = entity.get('name', 'Unknown')
        if 'founded_year' in entity:
            name += f" ({entity['founded_year']})"
        formatted.append(name)
    
    result = ", ".join(formatted)
    if len(entities) > max_display:
        result += f" and {len(entities) - max_display} more"
    
    return result

def calculate_similarity_score(distance: float) -> float:
    """Convert distance to similarity score"""
    return max(0.0, 1.0 - distance)

def retry_on_failure(max_retries: int = 3, delay: float = 1.0):
    """Decorator to retry function on failure"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries:
                        logger = logging.getLogger(func.__module__)
                        logger.warning(f"Attempt {attempt + 1} failed for {func.__name__}: {e}")
                        time.sleep(delay * (2 ** attempt))  # Exponential backoff
                    else:
                        break
            
            raise last_exception
        return wrapper
    return decorator

class QueryPerformanceTracker:
    """Track query performance metrics"""
    
    def __init__(self):
        self.metrics = {}
    
    def track_query(self, query_id: str, stage: str, duration: float):
        """Track query stage performance"""
        if query_id not in self.metrics:
            self.metrics[query_id] = {}
        
        self.metrics[query_id][stage] = duration
    
    def get_total_time(self, query_id: str) -> float:
        """Get total query processing time"""
        if query_id not in self.metrics:
            return 0.0
        
        return sum(self.metrics[query_id].values())
    
    def get_metrics(self, query_id: str) -> Dict[str, float]:
        """Get all metrics for a query"""
        return self.metrics.get(query_id, {})
    
    def clear_metrics(self, query_id: str = None):
        """Clear metrics for a specific query or all queries"""
        if query_id:
            self.metrics.pop(query_id, None)
        else:
            self.metrics.clear()

# Global performance tracker instance
performance_tracker = QueryPerformanceTracker()
