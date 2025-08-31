# GraphRAG Company Knowledge Graph

A full-stack GraphRAG application for exploring startup/company relationships using Apache TinkerPop, Google Gemini, and Streamlit.

![GraphRAG Architecture](https://img.shields.io/badge/GraphRAG-Apache_TinkerPop_+_Gemini_+_Streamlit-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## 🌟 Features

- **Graph Database**: Apache TinkerPop with Gremlin API for storing company relationships
- **Embeddings & LLM**: Google Gemini for text embeddings and natural language reasoning
- **Vector Search**: ChromaDB for semantic retrieval
- **Frontend**: Streamlit with interactive graph visualization
- **Backend**: FastAPI for graph and embedding services
- **GraphRAG Pipeline**: Semantic retrieval → graph expansion → LLM response

## 🏗️ Architecture

```
graphrag-app/
├── backend/                    # FastAPI services
│   ├── main.py                 # FastAPI server with API endpoints
│   ├── graph_client.py         # Gremlin graph operations
│   ├── embedding_client.py     # Gemini embeddings + ChromaDB
│   ├── rag_pipeline.py         # GraphRAG orchestration
│   ├── config.py               # Configuration management
│   ├── utils.py                # Utility functions
│   ├── requirements.txt        # Python dependencies
│   └── Dockerfile              # Backend container
├── frontend/                   # Streamlit UI
│   ├── app.py                  # Main Streamlit application
│   ├── requirements.txt        # Frontend dependencies
│   └── Dockerfile              # Frontend container
├── data/                       # Company dataset
│   └── companies.csv           # Startup/company data
├── scripts/                    # Data ingestion
│   └── data_loader.py          # Load CSV → Graph + Vector DB
├── setup.sh                    # Automated setup script
├── docker-compose.yml          # Multi-container deployment
├── .env.example                # Environment variables template
└── README.md                   # This file
```

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)

```bash
# Clone or navigate to the project directory
cd graphrag-app

# Run the setup script
./setup.sh

# Follow the prompts to configure your environment
```

### Option 2: Manual Setup

1. **Environment Setup**:
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

2. **Configure Environment**:
```bash
# Copy environment template
cp .env.example .env

# Edit .env with your Google API key
nano .env
```

3. **Start Gremlin Server**:
```bash
# Download Apache TinkerPop Gremlin Server
wget https://archive.apache.org/dist/tinkerpop/3.7.0/apache-tinkerpop-gremlin-server-3.7.0-bin.zip
unzip apache-tinkerpop-gremlin-server-3.7.0-bin.zip
cd apache-tinkerpop-gremlin-server-3.7.0

# Start server
bin/gremlin-server.sh start
```

4. **Load Data**:
```bash
# Run data loader
python scripts/data_loader.py
```

5. **Start Application**:
```bash
# Terminal 1: Start backend
cd backend
uvicorn main:app --reload

# Terminal 2: Start frontend
cd frontend
streamlit run app.py
```

### Option 3: Docker Deployment

```bash
# Set your Google API key
export GOOGLE_API_KEY="your_api_key_here"

# Start all services
docker-compose up -d

# Load data (after services are running)
docker-compose exec backend python ../scripts/data_loader.py
```

## 🔧 Configuration

### Required Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GOOGLE_API_KEY` | Google Gemini API key | **Required** |
| `GREMLIN_ENDPOINT` | Gremlin server endpoint | `ws://localhost:8182/gremlin` |
| `CHROMA_DB_PATH` | ChromaDB storage path | `./chroma_db` |

### Optional Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `DEFAULT_TOP_K` | Default search results | `10` |
| `MAX_TOP_K` | Maximum search results | `50` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `API_PORT` | Backend API port | `8000` |

## 📊 Data Schema

### Graph Schema

**Node Types:**
- **Company**: `name`, `headquarters`, `founded_year`, `description`
- **Founder**: `name`
- **Investor**: `name`
- **Industry**: `name`

**Relationship Types:**
- `(Founder) → founded → (Company)`
- `(Investor) → invested_in → (Company)`
- `(Company) → in_industry → (Industry)`
- `(Company) → subsidiary_of → (Parent Company)`

### Input Data Format

CSV with columns:
```csv
company,founder,investor,industry,parent_company,headquarters,founded_year,description
OpenAI,Sam Altman,Microsoft,AI,,San Francisco,2015,An AI research and deployment company...
```

## 🔍 Example Queries

The application supports natural language queries such as:

- **Investment Queries**:
  - "Which AI startups have Sequoia Capital as an investor?"
  - "What companies did Andreessen Horowitz invest in?"
  - "Who are the most active investors in fintech?"

- **Company Queries**:
  - "List AI companies founded after 2015"
  - "Find companies similar to OpenAI"
  - "What startups are subsidiaries of big tech companies?"

- **Industry Analysis**:
  - "Who are the most common investors across fintech companies?"
  - "Show me all healthcare tech startups in San Francisco"
  - "Compare AI companies by founding year"

- **Founder Queries**:
  - "Which founders have started multiple companies?"
  - "Find founders who worked at big tech before starting their companies"

## 🌐 API Endpoints

### Core GraphRAG
- `POST /query` - Process natural language queries
- `GET /health` - Health check and statistics

### Graph Operations
- `GET /companies/{name}/network` - Get company's complete network
- `GET /companies/by-investor/{investor}` - Companies by investor
- `GET /companies/by-industry/{industry}` - Companies by industry
- `GET /companies/by-year-range` - Companies by founding year

### Search & Discovery
- `GET /search/semantic` - Semantic search across entities
- `GET /companies/suggestions` - Company name autocomplete
- `GET /investors/most-active` - Most active investors

### Utilities
- `GET /statistics` - Overall knowledge graph statistics

## 📚 GraphRAG Pipeline

The application implements a sophisticated GraphRAG pipeline:

1. **Query Analysis**: Extract intent and entities using Gemini LLM
2. **Semantic Retrieval**: Find relevant entities using vector embeddings
3. **Graph Expansion**: Explore relationships in the graph database
4. **Context Assembly**: Combine semantic and graph context
5. **Response Generation**: Generate natural language response using Gemini

## 🎨 User Interface

The Streamlit frontend provides:

- **Natural Language Query Interface**: Ask questions in plain English
- **Interactive Graph Visualization**: Explore company networks visually
- **Entity Exploration**: Browse companies, investors, founders, and industries
- **Performance Metrics**: Query processing time and relevance scores
- **Autocomplete**: Smart suggestions for company names

## 🧪 Development

### Running Tests
```bash
# Backend tests
cd backend
python -m pytest tests/

# Frontend tests
cd frontend
streamlit run app.py --server.headless true
```

### Adding New Data
```bash
# Update companies.csv with new data
python scripts/data_loader.py --incremental
```

### Custom Queries
Add new query patterns by extending the `rag_pipeline.py` file.

## 🚢 Deployment

### Production Deployment
```bash
# Using Docker Compose
docker-compose -f docker-compose.prod.yml up -d

# Or deploy to Kubernetes
kubectl apply -f k8s/
```

### Scaling Considerations
- Use a managed Gremlin service (AWS Neptune, Azure Cosmos DB)
- Scale ChromaDB with distributed deployment
- Use Google Cloud Run for auto-scaling

## 🛠️ Troubleshooting

### Common Issues

1. **Gremlin Connection Failed**:
   ```bash
   # Check if Gremlin server is running
   curl http://localhost:8182
   ```

2. **Google API Errors**:
   ```bash
   # Verify API key
   export GOOGLE_API_KEY="your_key"
   ```

3. **Memory Issues**:
   ```bash
   # Increase Docker memory limits
   docker-compose up --scale backend=2
   ```

### Logs
```bash
# View application logs
tail -f graphrag.log

# Docker logs
docker-compose logs -f backend
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature-name`
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Apache TinkerPop for graph database capabilities
- Google Gemini for embeddings and LLM
- ChromaDB for vector storage
- Streamlit for the beautiful UI
- FastAPI for the robust backend

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review example queries

---

**Built with ❤️ for the startup ecosystem**
