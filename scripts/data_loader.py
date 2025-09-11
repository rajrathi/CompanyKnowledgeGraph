"""
Data Loader Script
Loads CSV data into both the graph database and vector embeddings.
"""

import os
import sys
import pandas as pd
import logging
from typing import Dict, Any
from dotenv import load_dotenv

# Add backend directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))

from graph_client import GremlinGraphClient
from embedding_client import GeminiEmbeddingClient

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataLoader:
    """
    Loads company data into graph database and vector embeddings
    """
    
    def __init__(self):
        """Initialize data loader with clients"""
        try:
            # Initialize clients
            self.graph_client = GremlinGraphClient()
            self.embedding_client = GeminiEmbeddingClient()
            
            # Track created entities to avoid duplicates
            self.created_entities = {
                'founders': {},
                'investors': {},
                'industries': {},
                'companies': {}
            }
            
            logger.info("Data loader initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize data loader: {e}")
            raise
    
    def load_data(self, csv_path: str, clear_existing: bool = True):
        """
        Load data from CSV into graph and embeddings
        
        Args:
            csv_path: Path to the CSV file
            clear_existing: Whether to clear existing data first
        """
        try:
            logger.info(f"Loading data from {csv_path}")
            
            # Load CSV
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded {len(df)} companies from CSV")
            
            # Clear existing data if requested
            if clear_existing:
                logger.info("Clearing existing data...")
                self.graph_client.clear_graph()
                self.embedding_client.clear_collections()
            
            # Process each company
            for index, row in df.iterrows():
                try:
                    self._process_company_row(row)
                    if (index + 1) % 10 == 0:
                        logger.info(f"Processed {index + 1}/{len(df)} companies")
                except Exception as e:
                    logger.error(f"Error processing company {row.get('company', 'Unknown')}: {e}")
                    continue
            
            logger.info("Data loading completed successfully")
            self._print_summary()
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def _process_company_row(self, row: pd.Series):
        """Process a single company row"""
        company_data = row.to_dict()
        
        # Clean data with proper type handling for JanusGraph
        for key, value in company_data.items():
            if pd.isna(value) or value == 'N/A' or value == '':
                if key == 'founded_year':
                    company_data[key] = 0  # Set to 0 for numeric fields
                else:
                    company_data[key] = ''  # Set to empty string for text fields
            elif key == 'founded_year':
                # Ensure founded_year is a valid integer
                try:
                    # Convert to string first to handle any decimal values, then to int
                    year_str = str(value).strip()
                    if year_str and year_str != '0':
                        company_data[key] = int(float(year_str))
                    else:
                        company_data[key] = 0
                except (ValueError, TypeError):
                    company_data[key] = 0
            else:
                # Ensure string fields are properly converted to strings
                company_data[key] = str(value).strip() if value else ''
        
        # Validate required field
        if not company_data.get('company'):
            logger.error(f"Skipping row with missing company name: {company_data}")
            return
        
        # Create company node
        company_id = self.graph_client.create_company_node(company_data)
        self.created_entities['companies'][company_data['company']] = company_id
        
        # Add company embedding
        # self.embedding_client.add_company_embedding(str(company_id), company_data)
        
        # Process founder
        if company_data.get('founder'):
            founder_name = company_data['founder'].strip()
            if founder_name:
                founder_id = self._get_or_create_founder(founder_name, [company_data['company']])
                self.graph_client.create_founded_relationship(founder_id, company_id)
        
        # Process investor
        if company_data.get('investor'):
            investor_name = company_data['investor'].strip()
            if investor_name:
                investor_id = self._get_or_create_investor(investor_name)
                self.graph_client.create_invested_relationship(investor_id, company_id)
        
        # Process industry
        if company_data.get('industry'):
            industry_name = company_data['industry'].strip()
            if industry_name:
                industry_id = self._get_or_create_industry(industry_name)
                self.graph_client.create_industry_relationship(company_id, industry_id)
        
        # Process parent company
        if company_data.get('parent_company'):
            parent_name = company_data['parent_company'].strip()
            if parent_name:
                parent_id = self._get_or_create_parent_company(parent_name)
                self.graph_client.create_subsidiary_relationship(company_id, parent_id)
    
    def _get_or_create_founder(self, founder_name: str, companies: list = None) -> str:
        """Get or create founder node"""
        if founder_name in self.created_entities['founders']:
            return self.created_entities['founders'][founder_name]
        
        founder_id = self.graph_client.create_founder_node(founder_name)
        self.created_entities['founders'][founder_name] = founder_id
        
        # Add founder embedding
        self.embedding_client.add_founder_embedding(
            str(founder_id), 
            founder_name, 
            companies or []
        )
        
        return founder_id
    
    def _get_or_create_investor(self, investor_name: str) -> str:
        """Get or create investor node"""
        if investor_name in self.created_entities['investors']:
            return self.created_entities['investors'][investor_name]
        
        investor_id = self.graph_client.create_investor_node(investor_name)
        self.created_entities['investors'][investor_name] = investor_id
        
        # Add investor embedding
        self.embedding_client.add_investor_embedding(
            str(investor_id), 
            investor_name
        )
        
        return investor_id
    
    def _get_or_create_industry(self, industry_name: str) -> str:
        """Get or create industry node"""
        if industry_name in self.created_entities['industries']:
            return self.created_entities['industries'][industry_name]
        
        industry_id = self.graph_client.create_industry_node(industry_name)
        self.created_entities['industries'][industry_name] = industry_id
        
        # Add industry embedding with description
        industry_descriptions = {
            'AI': 'Artificial Intelligence and machine learning companies',
            'Fintech': 'Financial technology companies',
            'SaaS': 'Software as a Service companies',
            'Health Tech': 'Healthcare technology companies',
            'E-commerce': 'Electronic commerce companies',
            'Data & AI': 'Data analytics and AI platform companies',
            'Developer Tools': 'Software development tools and platforms',
            'Defense Tech': 'Defense and security technology companies',
            'Aerospace': 'Aerospace and space technology companies'
        }
        
        description = industry_descriptions.get(industry_name, f'{industry_name} industry companies')
        
        self.embedding_client.add_industry_embedding(
            str(industry_id), 
            industry_name, 
            description
        )
        
        return industry_id
    
    def _get_or_create_parent_company(self, parent_name: str) -> str:
        """Get or create parent company node"""
        if parent_name in self.created_entities['companies']:
            return self.created_entities['companies'][parent_name]
        
        # Create parent company as a regular company
        parent_data = {
            'company': parent_name,
            'founder': '',
            'investor': '',
            'industry': '',
            'parent_company': '',
            'headquarters': '',
            'founded_year': '',
            'description': f'{parent_name} - Parent company'
        }
        
        parent_id = self.graph_client.create_company_node(parent_data)
        self.created_entities['companies'][parent_name] = parent_id
        
        # Add parent company embedding
        self.embedding_client.add_company_embedding(str(parent_id), parent_data)
        
        return parent_id
    
    def _print_summary(self):
        """Print loading summary"""
        logger.info("=== DATA LOADING SUMMARY ===")
        logger.info(f"Companies created: {len(self.created_entities['companies'])}")
        logger.info(f"Founders created: {len(self.created_entities['founders'])}")
        logger.info(f"Investors created: {len(self.created_entities['investors'])}")
        logger.info(f"Industries created: {len(self.created_entities['industries'])}")
        
        # Get embedding statistics
        stats = self.embedding_client.get_collection_stats()
        logger.info("=== EMBEDDING STATISTICS ===")
        for collection, count in stats.items():
            logger.info(f"{collection.title()}: {count} embeddings")
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            if hasattr(self, 'graph_client'):
                self.graph_client.close()
            logger.info("Data loader cleanup completed")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


def main():
    """Main function to run data loading"""
    # Get data file path
    script_dir = os.path.dirname(__file__)
    data_file = os.path.join(script_dir, '..', 'data', 'companies.csv')
    
    if not os.path.exists(data_file):
        logger.error(f"Data file not found: {data_file}")
        return
    
    # Initialize loader
    loader = DataLoader()
    
    try:
        # Load data
        loader.load_data(data_file, clear_existing=True)
        logger.info("Data loading completed successfully!")
        
    except Exception as e:
        logger.error(f"Data loading failed: {e}")
        return
    finally:
        loader.cleanup()

if __name__ == "__main__":
    main()
