#!/bin/bash

# GraphRAG Application Setup Script

set -e

echo "🚀 Setting up GraphRAG Company Knowledge Graph Application"

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to detect OS
detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if [ -f /etc/lsb-release ] || [ -f /etc/debian_version ]; then
            echo "ubuntu"
        else
            echo "linux"
        fi
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "macos"
    else
        echo "unknown"
    fi
}

# Check dependencies
echo "📋 Checking dependencies..."

if ! command_exists python3; then
    echo "❌ Python 3 is required but not installed."
    exit 1
fi

# Check Java installation (required for Apache TinkerPop Gremlin Server)
echo "☕ Checking Java installation..."
if ! command_exists java; then
    echo "❌ Java is required for Apache TinkerPop Gremlin Server but not installed."
    OS=$(detect_os)
    echo ""
    echo "📖 Please install Java 11 or higher:"
    echo ""
    if [ "$OS" = "ubuntu" ]; then
        echo "   For Ubuntu/Debian:"
        echo "   sudo apt update"
        echo "   sudo apt install openjdk-11-jdk"
        echo ""
        echo "   Alternative (using SDKMAN):"
        echo "   curl -s \"https://get.sdkman.io\" | bash"
        echo "   source ~/.sdkman/bin/sdkman-init.sh"
        echo "   sdk install java 11.0.2-open"
    elif [ "$OS" = "macos" ]; then
        echo "   For macOS:"
        echo "   brew install openjdk@11"
        echo "   export PATH=\"/usr/local/opt/openjdk@11/bin:\$PATH\""
        echo "   export JAVA_HOME=\"/usr/local/opt/openjdk@11\""
        echo ""
        echo "   Alternative (using SDKMAN):"
        echo "   curl -s \"https://get.sdkman.io\" | bash"
        echo "   source ~/.sdkman/bin/sdkman-init.sh"
        echo "   sdk install java 11.0.2-open"
    else
        echo "   Please install Java 11 or higher for your system"
        echo "   Visit: https://adoptopenjdk.net/"
    fi
    echo ""
    echo "   After installation, run this script again."
    exit 1
else
    JAVA_VERSION=$(java -version 2>&1 | head -n 1 | cut -d'"' -f2)
    echo "✅ Java found: $JAVA_VERSION"
fi

# Check if uv is installed, if not install it
if ! command_exists uv; then
    echo "📦 uv package manager not found. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Source the shell to get uv in PATH
    export PATH="$HOME/.cargo/bin:$PATH"
    if ! command_exists uv; then
        echo "❌ Failed to install uv. Please install it manually: https://github.com/astral-sh/uv"
        exit 1
    fi
    echo "✅ uv installed successfully"
else
    echo "✅ uv package manager found"
fi

echo "✅ Python dependencies found"

# Create virtual environment using uv
echo "🏗️  Creating virtual environment with uv..."
uv venv 
source .venv/bin/activate

# Install backend dependencies
echo "📦 Installing backend dependencies with uv..."
cd backend
uv pip install -r requirements.txt
cd ..

# Install frontend dependencies
echo "📦 Installing frontend dependencies with uv..."
cd frontend
uv pip install -r requirements.txt
cd ..

# Set up environment variables
echo "⚙️  Setting up environment variables..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "📝 Created .env file from template. Please edit it with your API keys."
    echo "   Required: GOOGLE_API_KEY"
    echo "   Optional: GREMLIN_ENDPOINT (defaults to local server)"
fi

# Create data directories
echo "📁 Creating data directories..."
mkdir -p data/gremlin
mkdir -p data/chroma_db

# Download and setup Gremlin Server (optional)
echo "🔧 Gremlin Server Setup"
read -p "Do you want to download and setup Apache TinkerPop Gremlin Server locally? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "📥 Downloading Apache TinkerPop Gremlin Server..."
    GREMLIN_VERSION="3.7.0"
    GREMLIN_DIR="apache-tinkerpop-gremlin-server-${GREMLIN_VERSION}"
    GREMLIN_ZIP="${GREMLIN_DIR}-bin.zip"
    
    if [ ! -d "$GREMLIN_DIR" ]; then
        curl -O "https://archive.apache.org/dist/tinkerpop/${GREMLIN_VERSION}/${GREMLIN_ZIP}"
        unzip "$GREMLIN_ZIP"
        rm "$GREMLIN_ZIP"
        echo "✅ Gremlin Server downloaded and extracted"
    else
        echo "✅ Gremlin Server already exists"
    fi
    
    echo "🔧 To start Gremlin Server, run:"
    echo "   cd ${GREMLIN_DIR}"
    
    # Provide OS-specific Java setup instructions
    OS=$(detect_os)
    if [ "$OS" = "ubuntu" ]; then
        echo "   # Ensure Java is in PATH (Ubuntu/Debian):"
        echo "   export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64"
        echo "   export PATH=\$JAVA_HOME/bin:\$PATH"
    elif [ "$OS" = "macos" ]; then
        echo "   # Ensure Java is in PATH (macOS with Homebrew):"
        echo "   export JAVA_HOME=/usr/local/opt/openjdk@11"
        echo "   export PATH=\$JAVA_HOME/bin:\$PATH"
    fi
    echo "   ./bin/gremlin-server.sh start"
    echo ""
    echo "   💡 Tip: Add the export commands to your ~/.bashrc or ~/.zshrc for permanent setup"
fi

echo ""
echo "🎉 Setup complete!"
echo ""
echo "📖 Next steps:"
echo "1. Edit .env file with your Google API key"
echo "2. Start Gremlin Server (if using local setup)"
echo "3. Load data: python scripts/data_loader.py"
echo "4. Start backend: cd backend && uvicorn main:app --reload"
echo "5. Start frontend: cd frontend && streamlit run app.py"
echo ""
echo "🌐 Access the application at:"
echo "   Frontend: http://localhost:8501"
echo "   Backend API: http://localhost:8000"
echo "   API Docs: http://localhost:8000/docs"
echo ""
echo "� Troubleshooting:"
echo "   If Gremlin Server fails to start:"
echo "   1. Verify Java installation: java -version"
echo "   2. Check JAVA_HOME is set: echo \$JAVA_HOME"
echo "   3. Check Gremlin logs: tail -f apache-tinkerpop-gremlin-server-*/logs/gremlin.log"
echo "   4. Ensure port 8182 is free: netstat -an | grep 8182"
echo ""
echo "�📚 For more information, see README.md"
