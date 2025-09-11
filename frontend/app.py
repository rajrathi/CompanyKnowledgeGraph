"""
Streamlit Frontend for GraphRAG Company Knowledge Graph
Interactive UI for querying the company knowledge graph.
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
import json
from typing import Dict, List, Any
import time

# Page configuration
st.set_page_config(
    page_title="Company Knowledge Graph",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration
API_BASE_URL = "http://localhost:8000"

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .query-response {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
        color: #000000;
    }
    .entity-tag {
        display: inline-block;
        background-color: #e3f2fd;
        color: #1976d2;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        margin: 0.1rem;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions
def make_api_request(endpoint: str, params: Dict = None) -> Dict:
    """Make API request with error handling"""
    try:
        url = f"{API_BASE_URL}{endpoint}"
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return {}
    except Exception as e:
        st.error(f"Unexpected error: {str(e)}")
        return {}

def make_api_post(endpoint: str, data: Dict) -> Dict:
    """Make POST API request with error handling"""
    try:
        url = f"{API_BASE_URL}{endpoint}"
        response = requests.post(url, json=data, timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return {}
    except Exception as e:
        st.error(f"Unexpected error: {str(e)}")
        return {}

def create_network_graph(graph_context: Dict) -> go.Figure:
    """Create interactive network graph using Plotly"""
    G = nx.Graph()
    
    # Add nodes
    node_colors = {
        'company': '#1f77b4',
        'founder': '#ff7f0e', 
        'investor': '#2ca02c',
        'industry': '#d62728'
    }
    
    # Add company nodes
    for company in graph_context.get('companies', []):
        G.add_node(company['name'], type='company', **company)
    
    # Add founder nodes
    for founder in graph_context.get('founders', []):
        G.add_node(founder['name'], type='founder', **founder)
    
    # Add investor nodes
    for investor in graph_context.get('investors', []):
        G.add_node(investor['name'], type='investor', **investor)
    
    # Add industry nodes
    for industry in graph_context.get('industries', []):
        G.add_node(industry['name'], type='industry', **industry)
    
    # Add edges from relationships
    for rel in graph_context.get('relationships', []):
        if rel['source'] in G.nodes and rel['target'] in G.nodes:
            G.add_edge(rel['source'], rel['target'], type=rel['type'])
    
    if len(G.nodes) == 0:
        return go.Figure()
    
    # Create layout
    pos = nx.spring_layout(G, k=3, iterations=50)
    
    # Prepare node traces
    node_traces = {}
    for node_type in ['company', 'founder', 'investor', 'industry']:
        node_traces[node_type] = go.Scatter(
            x=[], y=[], mode='markers+text',
            name=node_type.title(),
            marker=dict(size=20, color=node_colors[node_type]),
            text=[], textposition='top center',
            hoverinfo='text', hovertext=[]
        )
    
    # Add nodes to traces
    for node, data in G.nodes(data=True):
        node_type = data.get('type', 'company')
        x, y = pos[node]
        
        node_traces[node_type]['x'] += (x,)
        node_traces[node_type]['y'] += (y,)
        node_traces[node_type]['text'] += (node,)
        
        # Create hover text
        hover_text = f"<b>{node}</b><br>"
        hover_text += f"Type: {node_type.title()}<br>"
        if node_type == 'company':
            hover_text += f"Founded: {data.get('founded_year', 'N/A')}<br>"
            hover_text += f"HQ: {data.get('headquarters', 'N/A')}<br>"
        
        node_traces[node_type]['hovertext'] += (hover_text,)
    
    # Create edge trace
    edge_trace = go.Scatter(
        x=[], y=[], mode='lines',
        line=dict(width=2, color='#888'),
        showlegend=False, hoverinfo='none'
    )
    
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_trace['x'] += (x0, x1, None)
        edge_trace['y'] += (y0, y1, None)
    
    # Create figure
    fig = go.Figure(data=[edge_trace] + list(node_traces.values()))
    
    fig.update_layout(
        title="Company Knowledge Graph Network",
        showlegend=True,
        hovermode='closest',
        margin=dict(b=20,l=5,r=5,t=40),
        annotations=[ dict(
            text="Hover over nodes for details",
            showarrow=False,
            xref="paper", yref="paper",
            x=0.005, y=-0.002,
            xanchor='left', yanchor='bottom',
            font=dict(color="#888", size=12)
        )],
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=500
    )
    
    return fig

def display_entity_summary(graph_context: Dict):
    """Display summary of entities in the graph context"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Companies", len(graph_context.get('companies', [])))
    
    with col2:
        st.metric("Founders", len(graph_context.get('founders', [])))
    
    with col3:
        st.metric("Investors", len(graph_context.get('investors', [])))
    
    with col4:
        st.metric("Industries", len(graph_context.get('industries', [])))

def display_semantic_results(semantic_results: Dict):
    """Display semantic search results"""
    for entity_type, results in semantic_results.items():
        if results:
            st.subheader(f"{entity_type.title()} Results")
            
            # Create DataFrame
            df_data = []
            for result in results[:5]:  # Show top 5
                metadata = result.get('metadata', {})
                df_data.append({
                    'Name': metadata.get('name', 'Unknown'),
                    'Similarity Score': f"{result.get('similarity_score', 0):.3f}",
                    **{k: v for k, v in metadata.items() if k != 'name'}
                })
            
            if df_data:
                df = pd.DataFrame(df_data)
                st.dataframe(df, use_container_width=True)

# Main application
def main():
    # Header
    st.markdown('<div class="main-header">🏢 Company Knowledge Graph</div>', unsafe_allow_html=True)
    st.markdown("**Explore startup and company relationships using GraphRAG**")
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Controls")
        
        # API Health Check
        with st.expander("API Status", expanded=True):
            if st.button("Check API Health"):
                health = make_api_request("/health")
                if health:
                    st.success("✅ API is healthy")
                    if 'statistics' in health:
                        stats = health['statistics']
                        if 'embedding_stats' in stats:
                            for entity_type, count in stats['embedding_stats'].items():
                                st.metric(f"{entity_type.title()}", count)
                else:
                    st.error("❌ API is not responding")
        
        # Example queries
        st.subheader("💡 Example Queries")
        example_queries = [
            "Which AI startups have Sequoia Capital as an investor?",
            "List fintech companies founded after 2015",
            "Who are the most common investors in AI companies?",
            "What companies did Andreessen Horowitz invest in?",
            "Show me startups that are subsidiaries of big tech companies",
            "Find companies similar to OpenAI",
            "Which investors are most active in the fintech space?"
        ]
        
        selected_example = st.selectbox("Select an example:", [""] + example_queries)
        
        # Query settings
        st.subheader("⚙️ Query Settings")
        top_k = st.slider("Results per entity type", 1, 20, 10)
        show_graph = st.checkbox("Show network graph", value=True)
        show_semantic = st.checkbox("Show semantic results", value=True)
    
    # Main query interface
    st.header("🔍 Ask a Question")
    
    # Query input
    query_input = st.text_input(
        "Enter your question about companies, founders, investors, or industries:",
        value=selected_example,
        placeholder="e.g., Which AI companies did Microsoft invest in?",
        help="Ask questions in natural language about company relationships, investments, founders, etc."
    )
    
    col1, col2 = st.columns([3, 1])
    with col1:
        search_button = st.button("🔍 Search", type="primary", use_container_width=True)
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.rerun()
    
    # Process query
    if search_button and query_input.strip():
        with st.spinner("Processing your query..."):
            # Make API request
            response = make_api_post("/query", {
                "query": query_input,
                "top_k": top_k
            })
            
            if response and 'llm_response' in response:
                # Display processing time
                if 'processing_time' in response:
                    st.info(f"⏱️ Query processed in {response['processing_time']:.2f} seconds")
                
                # Main response
                st.header("📝 Response")
                with st.container():
                    st.markdown(f'<div class="query-response">{response["llm_response"]}</div>', 
                              unsafe_allow_html=True)
                
                # Entity summary
                if response.get('graph_context'):
                    st.header("📊 Entity Summary")
                    display_entity_summary(response['graph_context'])
                
                # Network graph
                if show_graph and response.get('graph_context'):
                    st.header("🕸️ Network Graph")
                    fig = create_network_graph(response['graph_context'])
                    if fig.data:
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No network data available for visualization")
                
                # Semantic results
                if show_semantic and response.get('semantic_results'):
                    st.header("🔍 Semantic Search Results")
                    display_semantic_results(response['semantic_results'])
                
                # Intent analysis (collapsible)
                with st.expander("🧠 Query Analysis", expanded=False):
                    if response.get('intent_analysis'):
                        st.json(response['intent_analysis'])
                
                # Raw context (collapsible)
                with st.expander("📋 Raw Context", expanded=False):
                    if response.get('context_package'):
                        st.text(response['context_package'])
    
    # Additional features
    st.header("🔧 Additional Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏢 Company Network Explorer")
        company_name = st.text_input("Enter company name:", placeholder="e.g., OpenAI")
        
        if st.button("Explore Network"):
            if company_name.strip():
                network_data = make_api_request(f"/companies/{company_name}/network")
                if network_data:
                    st.success(f"Found network for {company_name}")
                    
                    # Display network info
                    company = network_data.get('company', {})
                    st.write(f"**Founded:** {company.get('founded_year', 'N/A')}")
                    st.write(f"**Headquarters:** {company.get('headquarters', 'N/A')}")
                    st.write(f"**Description:** {company.get('description', 'N/A')}")
                    
                    # Display connections
                    if network_data.get('founders'):
                        st.write("**Founders:** " + ", ".join([f['name'] for f in network_data['founders']]))
                    if network_data.get('investors'):
                        st.write("**Investors:** " + ", ".join([i['name'] for i in network_data['investors']]))
                    if network_data.get('industries'):
                        st.write("**Industries:** " + ", ".join([i['name'] for i in network_data['industries']]))
    
    with col2:
        st.subheader("📈 Most Active Investors")
        investor_limit = st.number_input("Number of investors", 1, 20, 10)
        
        if st.button("Get Top Investors"):
            investors_data = make_api_request("/investors/most-active", {"limit": investor_limit})
            if investors_data and 'investors' in investors_data:
                df_investors = pd.DataFrame(investors_data['investors'])
                if not df_investors.empty:
                    st.dataframe(df_investors[['name', 'investment_count']], use_container_width=True)
                    
                    # Create bar chart
                    fig = px.bar(
                        df_investors, 
                        x='investment_count', 
                        y='name',
                        orientation='h',
                        title="Most Active Investors"
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>GraphRAG Company Knowledge Graph | Powered by Apache TinkerPop, Google Gemini, and Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
