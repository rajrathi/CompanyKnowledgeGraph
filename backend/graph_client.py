"""
Graph Client for Apache TinkerPop Gremlin
Handles all graph database operations for the company knowledge graph.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from gremlin_python.driver import client, serializer
from gremlin_python.process.anonymous_traversal import traversal
from gremlin_python.process.graph_traversal import __
from gremlin_python.process.traversal import T, P, Order
from gremlin_python.driver.driver_remote_connection import DriverRemoteConnection

logger = logging.getLogger(__name__)

class GremlinGraphClient:
    """
    Client for interacting with Apache TinkerPop Gremlin Server
    """
    
    def __init__(self, endpoint: str = None):
        """
        Initialize Gremlin client
        
        Args:
            endpoint: Gremlin server WebSocket endpoint
        """
        self.endpoint = endpoint or os.getenv("GREMLIN_ENDPOINT", "ws://localhost:8182/gremlin")
        self.client = None
        self.g = None
        self._connect()
    
    def _connect(self):
        """Establish connection to Gremlin server"""
        try:
            # For remote Gremlin server
            self.client = client.Client(self.endpoint, 'g')
            
            # For traversal operations
            remoteConn = DriverRemoteConnection(self.endpoint, 'g')
            self.g = traversal().withRemote(remoteConn)
            
            logger.info(f"Connected to Gremlin server at {self.endpoint}")
        except Exception as e:
            logger.error(f"Failed to connect to Gremlin server: {e}")
            raise
    
    def clear_graph(self):
        """Clear all vertices and edges from the graph"""
        try:
            self.g.V().drop().iterate()
            logger.info("Graph cleared successfully")
        except Exception as e:
            logger.error(f"Error clearing graph: {e}")
            raise
    
    def create_company_node(self, company_data: Dict[str, Any]) -> str:
        """
        Create a company vertex in the graph
        
        Args:
            company_data: Dictionary containing company information
            
        Returns:
            Vertex ID of created company node
        """
        try:
            vertex = (self.g.addV('Company')
                     .property('name', company_data['company'])
                     .property('headquarters', company_data.get('headquarters', ''))
                     .property('founded_year', int(company_data.get('founded_year', 0)) if company_data.get('founded_year') else 0)
                     .property('description', company_data.get('description', ''))
                     .next())
            
            return vertex.id
        except Exception as e:
            logger.error(f"Error creating company node: {e}")
            raise
    
    def create_founder_node(self, founder_name: str) -> str:
        """Create a founder vertex"""
        try:
            # Check if founder already exists
            existing = self.g.V().hasLabel('Founder').has('name', founder_name).toList()
            if existing:
                return existing[0].id
            
            vertex = (self.g.addV('Founder')
                     .property('name', founder_name)
                     .next())
            
            return vertex.id
        except Exception as e:
            logger.error(f"Error creating founder node: {e}")
            raise
    
    def create_investor_node(self, investor_name: str) -> str:
        """Create an investor vertex"""
        try:
            # Check if investor already exists
            existing = self.g.V().hasLabel('Investor').has('name', investor_name).toList()
            if existing:
                return existing[0].id
            
            vertex = (self.g.addV('Investor')
                     .property('name', investor_name)
                     .next())
            
            return vertex.id
        except Exception as e:
            logger.error(f"Error creating investor node: {e}")
            raise
    
    def create_industry_node(self, industry_name: str) -> str:
        """Create an industry vertex"""
        try:
            # Check if industry already exists
            existing = self.g.V().hasLabel('Industry').has('name', industry_name).toList()
            if existing:
                return existing[0].id
            
            vertex = (self.g.addV('Industry')
                     .property('name', industry_name)
                     .next())
            
            return vertex.id
        except Exception as e:
            logger.error(f"Error creating industry node: {e}")
            raise
    
    def create_founded_relationship(self, founder_id: str, company_id: str):
        """Create 'founded' relationship between founder and company"""
        try:
            self.g.V(founder_id).addE('founded').to(__.V(company_id)).iterate()
        except Exception as e:
            logger.error(f"Error creating founded relationship: {e}")
            raise
    
    def create_invested_relationship(self, investor_id: str, company_id: str):
        """Create 'invested_in' relationship between investor and company"""
        try:
            self.g.V(investor_id).addE('invested_in').to(__.V(company_id)).iterate()
        except Exception as e:
            logger.error(f"Error creating invested relationship: {e}")
            raise
    
    def create_industry_relationship(self, company_id: str, industry_id: str):
        """Create 'in_industry' relationship between company and industry"""
        try:
            self.g.V(company_id).addE('in_industry').to(__.V(industry_id)).iterate()
        except Exception as e:
            logger.error(f"Error creating industry relationship: {e}")
            raise
    
    def create_subsidiary_relationship(self, company_id: str, parent_company_id: str):
        """Create 'subsidiary_of' relationship between company and parent"""
        try:
            self.g.V(company_id).addE('subsidiary_of').to(__.V(parent_company_id)).iterate()
        except Exception as e:
            logger.error(f"Error creating subsidiary relationship: {e}")
            raise
    
    def find_companies_by_investor(self, investor_name: str) -> List[Dict[str, Any]]:
        """Find all companies invested in by a specific investor"""
        try:
            results = (self.g.V()
                      .hasLabel('Investor')
                      .has('name', investor_name)
                      .out('invested_in')
                      .valueMap(True)
                      .toList())
            
            return [self._format_vertex_result(result) for result in results]
        except Exception as e:
            logger.error(f"Error finding companies by investor: {e}")
            return []
    
    def find_companies_by_industry(self, industry_name: str) -> List[Dict[str, Any]]:
        """Find all companies in a specific industry"""
        try:
            results = (self.g.V()
                      .hasLabel('Industry')
                      .has('name', industry_name)
                      .in_('in_industry')
                      .valueMap(True)
                      .toList())
            
            return [self._format_vertex_result(result) for result in results]
        except Exception as e:
            logger.error(f"Error finding companies by industry: {e}")
            return []
    
    def find_investors_by_industry(self, industry_name: str) -> List[Dict[str, Any]]:
        """Find all investors who invested in companies in a specific industry"""
        try:
            results = (self.g.V()
                      .hasLabel('Industry')
                      .has('name', industry_name)
                      .in_('in_industry')
                      .in_('invested_in')
                      .dedup()
                      .valueMap(True)
                      .toList())
            
            return [self._format_vertex_result(result) for result in results]
        except Exception as e:
            logger.error(f"Error finding investors by industry: {e}")
            return []
    
    def find_company_network(self, company_name: str) -> Dict[str, Any]:
        """Find the complete network around a company (founders, investors, industry)"""
        try:
            # Get company vertex
            company = (self.g.V()
                      .hasLabel('Company')
                      .has('name', company_name)
                      .valueMap(True)
                      .next())
            
            company_id = company[T.id]
            
            # Get founders
            founders = (self.g.V(company_id)
                       .in_('founded')
                       .valueMap(True)
                       .toList())
            
            # Get investors
            investors = (self.g.V(company_id)
                        .in_('invested_in')
                        .valueMap(True)
                        .toList())
            
            # Get industry
            industries = (self.g.V(company_id)
                         .out('in_industry')
                         .valueMap(True)
                         .toList())
            
            # Get parent company
            parent_companies = (self.g.V(company_id)
                               .out('subsidiary_of')
                               .valueMap(True)
                               .toList())
            
            return {
                'company': self._format_vertex_result(company),
                'founders': [self._format_vertex_result(f) for f in founders],
                'investors': [self._format_vertex_result(i) for i in investors],
                'industries': [self._format_vertex_result(i) for i in industries],
                'parent_companies': [self._format_vertex_result(p) for p in parent_companies]
            }
        except Exception as e:
            logger.error(f"Error finding company network: {e}")
            return {}
    
    def find_companies_by_year_range(self, start_year: int, end_year: int) -> List[Dict[str, Any]]:
        """Find companies founded within a year range"""
        try:
            results = (self.g.V()
                      .hasLabel('Company')
                      .has('founded_year', P.between(start_year, end_year))
                      .valueMap(True)
                      .toList())
            
            return [self._format_vertex_result(result) for result in results]
        except Exception as e:
            logger.error(f"Error finding companies by year range: {e}")
            return []
    
    def get_most_active_investors(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get investors with the most investments"""
        try:
            results = (self.g.V()
                      .hasLabel('Investor')
                      .project('investor', 'investment_count')
                      .by(__.valueMap(True))
                      .by(__.out('invested_in').count())
                      .order()
                      .by(__.select('investment_count'), Order.desc)
                      .limit(limit)
                      .toList())
            
            formatted_results = []
            for result in results:
                investor_data = self._format_vertex_result(result['investor'])
                investor_data['investment_count'] = result['investment_count']
                formatted_results.append(investor_data)
            
            return formatted_results
        except Exception as e:
            logger.error(f"Error getting most active investors: {e}")
            return []
    
    def _format_vertex_result(self, vertex_map: Dict[str, Any]) -> Dict[str, Any]:
        """Format Gremlin vertex result to a clean dictionary"""
        formatted = {}
        for key, value in vertex_map.items():
            if key == T.id:
                formatted['id'] = value
            elif key == T.label:
                formatted['label'] = value
            else:
                # Gremlin returns property values as lists
                formatted[key] = value[0] if isinstance(value, list) and value else value
        
        return formatted
    
    def close(self):
        """Close the Gremlin client connection"""
        try:
            if self.client:
                self.client.close()
            logger.info("Gremlin client connection closed")
        except Exception as e:
            logger.error(f"Error closing Gremlin client: {e}")
