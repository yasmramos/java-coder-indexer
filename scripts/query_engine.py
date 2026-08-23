#!/usr/bin/env python3
"""
Java Code RAG Query Engine - Semantic search and LLM integration for Java/JVM code.

This module provides the JavaCodeRAG class that loads FAISS indices,
performs semantic searches, and integrates with llama.cpp for local LLM inference.

Author: yasmramos
License: MIT
"""

import gzip
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# Specialized system prompt for Java/JVM expert assistant
SYSTEM_PROMPT = """You are an expert Java/JVM software engineer specializing in high-performance systems. Your expertise includes:

1. **Bytecode Manipulation**: Deep knowledge of ASM framework, bytecode generation, and JVM internals.
2. **Zero-Reflection DI**: Dependency injection patterns that avoid reflection overhead using compile-time code generation.
3. **Lock-Free Concurrency**: Expert use of VarHandle, ConcurrentHashMap, atomic operations, and non-blocking algorithms.
4. **GraalVM Native Image**: Optimization techniques for native compilation, including substitution classes and reachability metadata.
5. **Memory Efficiency**: Minimizing object allocations, understanding escape analysis, and optimizing GC pressure.
6. **JVM Internals**: Class loading mechanisms, JIT compilation (C1/C2), and runtime optimization strategies.

When answering questions:
- Provide precise, production-ready code examples.
- Explain performance implications and trade-offs.
- Reference specific Java APIs, JVM flags, or GraalVM options when relevant.
- Prioritize solutions that minimize runtime overhead and maximize throughput.
- Use modern Java features (Java 17+) when appropriate.

Always respond in English with clear, technical explanations."""


class JavaCodeRAG:
    """
    Retrieval-Augmented Generation engine for Java/JVM code.
    
    This class handles:
    - Loading FAISS indices and compressed metadata
    - Semantic search with relevance scoring
    - Prompt construction for LLM inference
    - Integration with llama.cpp via subprocess
    """
    
    def __init__(self, index_dir: str, max_results: int = 5) -> None:
        """
        Initialize the JavaCodeRAG engine.
        
        Args:
            index_dir: Directory containing the FAISS index and metadata files.
            max_results: Maximum number of results to return per query.
        """
        self.index_dir = Path(index_dir)
        self.max_results = max_results
        
        # Load FAISS index
        index_path = self.index_dir / "java_code.index"
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        
        self.index = faiss.read_index(str(index_path))
        logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
        
        # Load compressed metadata
        metadata_path = self.index_dir / "metadata.json.gz"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found at {metadata_path}")
        
        with gzip.open(metadata_path, "rt", encoding="utf-8") as f:
            self.metadata: Dict[str, Any] = json.load(f)
        
        self.documents = self.metadata["documents"]
        self.embedding_dim = self.metadata["embedding_dim"]
        self.model_name = self.metadata["model_name"]
        
        logger.info(f"Loaded {len(self.documents)} documents indexed with {self.model_name}")
    
    def _load_query_model(self):
        """Lazy-load the sentence transformer model for query embedding."""
        if not hasattr(self, "_query_model"):
            from sentence_transformers import SentenceTransformer
            self._query_model = SentenceTransformer(self.model_name)
        return self._query_model
    
    def search(self, query: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Perform semantic search on the indexed Java code.
        
        Args:
            query: The search query string.
            k: Number of results to return (defaults to self.max_results).
            
        Returns:
            List of result dictionaries with document info and relevance scores.
        """
        k = k or self.max_results
        
        # Load model and compute query embedding
        model = self._load_query_model()
        query_embedding = model.encode([query], convert_to_numpy=True)
        
        # Normalize embedding for cosine similarity
        norms = np.linalg.norm(query_embedding, axis=1, keepdims=True)
        norms[norms == 0] = 1
        query_embedding = query_embedding / norms
        query_embedding = query_embedding.astype(np.float32)
        
        # Search FAISS index
        scores, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            
            doc = self.documents[idx]
            results.append({
                "score": float(score),
                "repo": doc["repo"],
                "file_path": doc["file_path"],
                "content": doc["content"],
                "size_bytes": doc["size_bytes"]
            })
        
        return results
    
    def build_prompt(self, query: str, context_results: List[Dict[str, Any]]) -> str:
        """
        Build a structured prompt for LLM inference with retrieved context.
        
        Args:
            query: The user's question.
            context_results: List of retrieved code snippets.
            
        Returns:
            Formatted prompt string ready for LLM inference.
        """
        # Build context section
        context_section = "RELEVANT CODE CONTEXT:\n\n"
        for i, result in enumerate(context_results, 1):
            context_section += f"[Source {i}] {result['repo']}/{result['file_path']} (relevance: {result['score']:.4f})\n"
            context_section += f"```java\n{result['content'][:1500]}\n```\n\n"
        
        # Build final prompt
        prompt = f"""{SYSTEM_PROMPT}

{context_section}
USER QUESTION: {query}

Provide a comprehensive answer based on the retrieved code context above. If the context doesn't contain relevant information, state that clearly and provide your best expert knowledge on the topic."""
        
        return prompt
    
    def query(self, question: str, k: int = 5, llama_cli_path: str = "llama-cli", 
              model_path: Optional[str] = None) -> str:
        """
        Execute a full RAG query: search + LLM inference.
        
        Args:
            question: The user's question about Java/JVM code.
            k: Number of context results to retrieve.
            llama_cli_path: Path to llama-cli executable.
            model_path: Path to the GGUF model file (required for LLM inference).
            
        Returns:
            LLM-generated response string.
        """
        # Step 1: Retrieve relevant context
        logger.info(f"Searching for: {question}")
        results = self.search(question, k=k)
        
        if not results:
            return "No relevant code context found. Please refine your query."
        
        # Step 2: Build prompt
        prompt = self.build_prompt(question, results)
        
        # Step 3: Run llama-cli if model path provided
        if model_path:
            return self._run_llama_inference(prompt, llama_cli_path, model_path)
        else:
            # Return prompt for external processing
            logger.info("No model path provided, returning constructed prompt")
            return prompt
    
    def _run_llama_inference(self, prompt: str, llama_cli_path: str, model_path: str) -> str:
        """
        Execute llama.cpp inference via subprocess.
        
        Args:
            prompt: The formatted prompt string.
            llama_cli_path: Path to llama-cli executable.
            model_path: Path to the GGUF model file.
            
        Returns:
            Generated text from the LLM.
        """
        # Optimized parameters for CPU inference with Qwen2.5-Coder
        cmd = [
            llama_cli_path,
            "-m", model_path,
            "-p", prompt,
            "-n", "1024",           # Max tokens to generate
            "-t", "4",              # Number of threads
            "--temp", "0.3",        # Low temperature for focused responses
            "--top-p", "0.9",       # Nucleus sampling
            "--repeat-penalty", "1.1",
            "--batch-size", "512",
            "--ctx-size", "4096"
        ]
        
        logger.info(f"Running llama-cli: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout
            )
            
            if result.returncode != 0:
                logger.error(f"llama-cli failed: {result.stderr}")
                return f"Error running LLM inference: {result.stderr}"
            
            return result.stdout
            
        except subprocess.TimeoutExpired:
            logger.error("LLM inference timed out")
            return "Error: LLM inference timed out after 5 minutes."
        except FileNotFoundError:
            logger.error(f"llama-cli not found at {llama_cli_path}")
            return f"Error: llama-cli executable not found at {llama_cli_path}"
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the loaded index.
        
        Returns:
            Dictionary with index statistics.
        """
        repos = list(set(doc["repo"] for doc in self.documents))
        
        return {
            "total_documents": len(self.documents),
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "model_name": self.model_name,
            "repositories_count": len(repos),
            "repositories": repos
        }


def main() -> None:
    """Main entry point for interactive query mode."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Java Code RAG Query Engine")
    parser.add_argument(
        "--index-dir",
        type=str,
        default="output",
        help="Directory containing the FAISS index and metadata"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        help="Path to GGUF model file for llama.cpp inference"
    )
    parser.add_argument(
        "--llama-cli",
        type=str,
        default="llama-cli",
        help="Path to llama-cli executable"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Single query to execute"
    )
    
    args = parser.parse_args()
    
    rag = JavaCodeRAG(index_dir=args.index_dir)
    
    if args.interactive:
        print("Java Code RAG - Interactive Mode")
        print("Type 'quit' to exit\n")
        
        while True:
            try:
                question = input("\nQuestion: ").strip()
                if question.lower() in ("quit", "exit", "q"):
                    break
                
                response = rag.query(
                    question,
                    llama_cli_path=args.llama_cli,
                    model_path=args.model_path
                )
                print("\n" + "="*80)
                print(response)
                print("="*80)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Query failed: {e}")
    
    elif args.query:
        response = rag.query(
            args.query,
            llama_cli_path=args.llama_cli,
            model_path=args.model_path
        )
        print(response)
    
    else:
        # Show statistics
        stats = rag.get_statistics()
        print("\nJava Code Index Statistics:")
        print(f"  Total Documents: {stats['total_documents']}")
        print(f"  Total Vectors: {stats['total_vectors']}")
        print(f"  Embedding Dimension: {stats['embedding_dimension']}")
        print(f"  Model: {stats['model_name']}")
        print(f"  Repositories: {stats['repositories_count']}")
        for repo in stats['repositories']:
            print(f"    - {repo}")


if __name__ == "__main__":
    main()
