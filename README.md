# Java Code Indexer

A semantic indexing system for Java/JVM repositories that provides precise technical context to local LLMs (specifically Qwen2.5-Coder via llama.cpp).

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                     JAVA CODE INDEXER SYSTEM                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐          │
│  │   GitHub     │    │   Apache     │    │  OpenJDK     │          │
│  │ Repositories │    │  Projects    │    │   GraalVM    │          │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘          │
│         │                   │                   │                    │
│         └───────────────────┼───────────────────┘                    │
│                             │                                        │
│                    ┌────────▼────────┐                               │
│                    │  indexer.py     │                               │
│                    │  - Download     │                               │
│                    │  - Filter       │                               │
│                    │  - Embed        │                               │
│                    └────────┬────────┘                               │
│                             │                                        │
│                    ┌────────▼────────┐                               │
│                    │  FAISS Index    │                               │
│                    │  (IndexFlatIP)  │                               │
│                    └────────┬────────┘                               │
│                             │                                        │
│         ┌───────────────────┼───────────────────┐                    │
│         │                   │                   │                    │
│  ┌──────▼───────┐  ┌───────▼───────┐  ┌───────▼───────┐            │
│  │ query_engine │  │  validate_    │  │  GitHub       │            │
│  │ .py          │  │  index.py     │  │  Actions      │            │
│  │ - RAG Search │  │  - Integrity  │  │  - CI/CD      │            │
│  │ - llama.cpp  │  │  - Dimension  │  │  - Weekly     │            │
│  └──────┬───────┘  └───────────────┘  └───────────────┘            │
│         │                                                          │
│         ▼                                                          │
│  ┌──────────────┐                                                  │
│  │  llama.cpp   │                                                  │
│  │  Qwen2.5     │                                                  │
│  │  Coder       │                                                  │
│  └──────────────┘                                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- Git
- GitHub Personal Access Token (for increased API rate limits)

### Installation

```bash
# Clone the repository
git clone https://github.com/yasmramos/java-code-indexer.git
cd java-code-indexer

# Install dependencies
pip install -r scripts/requirements.txt
```

### Indexing Repositories

```bash
# Set your GitHub token (optional but recommended)
export GITHUB_TOKEN="ghp_your_token_here"

# Run the indexer
python scripts/indexer.py \
  --config config/repos.json \
  --output output \
  --github-token $GITHUB_TOKEN
```

### Querying the Index

```bash
# View index statistics
python scripts/query_engine.py --index-dir output

# Interactive mode (without LLM)
python scripts/query_engine.py \
  --index-dir output \
  --interactive

# Full RAG with llama.cpp
python scripts/query_engine.py \
  --index-dir output \
  --model-path /path/to/qwen2.5-coder.gguf \
  --llama-cli /path/to/llama-cli \
  --query "How does ConcurrentHashMap implement lock-free operations?"
```

### Validating the Index

```bash
python scripts/validate_index.py \
  --index-dir output \
  --exit-on-error
```

## Integration with llama.cpp

This system is designed to work with [llama.cpp](https://github.com/ggerganov/llama.cpp) for local LLM inference.

### Setup llama.cpp

```bash
# Clone and build llama.cpp
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
make -j4

# Download Qwen2.5-Coder model (example)
# Get GGUF format from HuggingFace or other sources
wget https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/.../qwen2.5-coder-7b-instruct.Q4_K_M.gguf
```

### Optimized Parameters

The query engine uses these optimized parameters for CPU inference:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `--temp` | 0.3 | Low temperature for focused, deterministic responses |
| `--top-p` | 0.9 | Nucleus sampling for coherent output |
| `--repeat-penalty` | 1.1 | Prevent repetitive generations |
| `--batch-size` | 512 | Optimize throughput |
| `--ctx-size` | 4096 | Sufficient context window |
| `-t` | 4 | Thread count (adjust to your CPU) |

### Example Workflow

```bash
# 1. Build the index (can be done in CI/CD)
python scripts/indexer.py --github-token $GITHUB_TOKEN

# 2. Validate the index
python scripts/validate_index.py --index-dir output

# 3. Query with LLM
python scripts/query_engine.py \
  --index-dir output \
  --model-path models/qwen2.5-coder-7b.Q4_K_M.gguf \
  --query "Show me examples of VarHandle usage for atomic operations"
```

## Configured Repositories

### Critical Projects
- `yasmramos/warmup-framework` - High-performance JVM warmup utilities
- `yasmramos/MindForge` - Advanced code generation framework
- `yasmramos/nullsafe` - Null safety annotations and utilities

### Enterprise Projects
- `apache/ofbiz-framework` - Apache OFBiz enterprise framework
- `apache/netbeans` - Apache NetBeans IDE

### JVM Internals
- `openjdk/jdk` - OpenJDK (filtered to `src/java.base`)
- `graalvm/native-build-tools` - GraalVM native image build tools

## Scalability Estimates

| Repository Size | Java Files | Index Size | RAM Required | Build Time* |
|-----------------|------------|------------|--------------|-------------|
| Small (< 100 files) | 50-100 | ~5 MB | < 1 GB | < 2 min |
| Medium (100-1000) | 500-1000 | ~50 MB | 2-4 GB | 5-15 min |
| Large (1000-5000) | 2000-5000 | ~200 MB | 4-7 GB | 15-45 min |
| XL (> 5000) | 10000+ | ~500 MB | 8-16 GB | 45-90 min |

*Build time on GitHub Actions runner (2 cores, 7GB RAM). Local performance may vary.

**Note**: The current implementation uses batched embedding (batch_size=32) to optimize memory usage for CI/CD environments with limited resources.

## Technical Use Cases

### 1. Lock-Free Pattern Discovery

```bash
python scripts/query_engine.py \
  --index-dir output \
  --query "lock-free ConcurrentHashMap VarHandle atomic compareAndSet"
```

**Expected Results**: Finds implementations of non-blocking data structures using `VarHandle`, `Unsafe`, or `AtomicReference`.

### 2. Bytecode Manipulation Examples

```bash
python scripts/query_engine.py \
  --index-dir output \
  --query "ASM bytecode generation ClassVisitor MethodVisitor"
```

**Expected Results**: Retrieves code using ASM framework for runtime bytecode generation.

### 3. GraalVM Native Image Configuration

```bash
python scripts/query_engine.py \
  --index-dir output \
  --query "GraalVM native image substitution class ReflectionRegistry"
```

**Expected Results**: Shows `@Substitute` classes and reachability metadata configurations.

### 4. Zero-Reflection DI Patterns

```bash
python scripts/query_engine.py \
  --index-dir output \
  --query "compile-time dependency injection code generation annotation processor"
```

**Expected Results**: Finds annotation processors and generated factory classes that avoid reflection.

## GitHub Actions Automation

The project includes a GitHub Actions workflow that:

- Runs weekly (Sundays at 2:00 AM UTC)
- Can be triggered manually via `workflow_dispatch`
- Uses `GITHUB_TOKEN` for increased API rate limits
- Validates the generated index
- Uploads results as artifacts (90-day retention)

### Manual Trigger

1. Go to **Actions** tab in your GitHub repository
2. Select **"Index Java Repositories"** workflow
3. Click **"Run workflow"**
4. Optionally enable debug logging
5. Download the artifact after completion

## Configuration

Edit `config/repos.json` to customize:

```json
{
  "repositories": {
    "critical": ["your/repo1", "your/repo2"],
    "enterprise": ["apache/project"],
    "jvm_internals": ["openjdk/jdk"]
  },
  "filters": {
    "include_patterns": ["*.java"],
    "exclude_patterns": ["test/**", "target/**"]
  },
  "technical_config": {
    "model_name": "all-MiniLM-L6-v2",
    "max_file_size_kb": 100,
    "embedding_batch_size": 32
  }
}
```

## Output Files

After indexing, the `output/` directory contains:

| File | Description |
|------|-------------|
| `java_code.index` | FAISS index file (binary) |
| `metadata.json.gz` | Compressed document metadata |
| `index_stats.json` | Human-readable statistics |

## Troubleshooting

### Rate Limit Exceeded

```bash
# Use a GitHub token to increase rate limit
export GITHUB_TOKEN="ghp_..."
```

### Memory Issues

```bash
# Reduce batch size in config/repos.json
"embedding_batch_size": 16  # Default is 32
```

### Index Validation Fails

```bash
# Check detailed error messages
python scripts/validate_index.py --index-dir output -v
```

## License

MIT License - See [LICENSE](LICENSE) file for details.

## Author

- **yasmramos** - [GitHub Profile](https://github.com/yasmramos)

## Contributing

Contributions are welcome! Please ensure:

1. Code is written in English
2. Comments and documentation are in English
3. Commits follow conventional commit format in English
4. All tests pass before submitting PRs
