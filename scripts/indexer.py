#!/usr/bin/env python3
"""
Java Code Indexer - Semantic indexing system for Java/JVM repositories.

This module provides the JavaCodeIndexer class that downloads repositories,
extracts Java files, computes embeddings, and builds a FAISS index for
semantic search capabilities.

Author: yasmramos
License: MIT
"""

import json
import gzip
import logging
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

import faiss
import numpy as np
from github import Github, Auth
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


class JavaCodeIndexer:
    """
    Indexes Java/JVM repositories semantically using FAISS and sentence-transformers.
    
    This class handles:
    - Repository download via GitHub API (zipball)
    - Java file extraction with configurable filters
    - Embedding computation in memory-efficient batches
    - FAISS index construction with L2 normalization for cosine similarity
    - Compressed metadata storage
    """
    
    def __init__(self, config_path: str, output_dir: str, github_token: Optional[str] = None) -> None:
        """
        Initialize the JavaCodeIndexer.
        
        Args:
            config_path: Path to the JSON configuration file.
            output_dir: Directory to store generated indices and metadata.
            github_token: Optional GitHub personal access token for increased rate limits.
        """
        self.config_path = Path(config_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)
        
        self.tech_config = self.config["technical_config"]
        self.model_name = self.tech_config["model_name"]
        self.max_file_size_bytes = self.tech_config["max_file_size_kb"] * 1024
        self.batch_size = self.tech_config["embedding_batch_size"]
        
        # Initialize GitHub client
        if github_token:
            auth = Auth.Token(github_token)
            self.gh = Github(auth=auth)
        else:
            self.gh = Github()
        
        # Load embedding model
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"Embedding dimension: {self.embedding_dim}")
        
        # Storage for indexed data
        self.documents: List[Dict[str, Any]] = []
        self.embeddings: List[np.ndarray] = []
    
    def _should_include_file(self, file_path: str, repo_name: str) -> bool:
        """
        Determine if a file should be included based on configuration filters.
        
        Args:
            file_path: Relative path of the file within the repository.
            repo_name: Full repository name (e.g., 'openjdk/jdk').
            
        Returns:
            True if the file should be included, False otherwise.
        """
        include_patterns = self.config["filters"]["include_patterns"]
        exclude_patterns = self.config["filters"]["exclude_patterns"]
        
        # Check JDK-specific filters
        jdk_filters = self.config.get("jdk_filters", {})
        if repo_name in jdk_filters:
            include_paths = jdk_filters[repo_name].get("include_paths", [])
            if include_paths:
                path_matches = any(
                    self._match_pattern(file_path, pattern.replace("**/", "**/"))
                    for pattern in include_paths
                )
                if not path_matches:
                    return False
        
        # Check include patterns
        include_match = any(
            self._match_pattern(file_path, pattern)
            for pattern in include_patterns
        )
        if not include_match:
            return False
        
        # Check exclude patterns
        exclude_match = any(
            self._match_pattern(file_path, pattern)
            for pattern in exclude_patterns
        )
        if exclude_match:
            return False
        
        return True
    
    @staticmethod
    def _match_pattern(file_path: str, pattern: str) -> bool:
        """
        Match a file path against a glob-like pattern.
        
        Args:
            file_path: The file path to match.
            pattern: The glob pattern (supports * and **).
            
        Returns:
            True if the pattern matches, False otherwise.
        """
        import fnmatch
        
        # Handle ** patterns
        if "**" in pattern:
            parts = pattern.split("**")
            if len(parts) == 2:
                prefix, suffix = parts
                prefix = prefix.rstrip("/")
                suffix = suffix.lstrip("/")
                
                if prefix and not file_path.startswith(prefix):
                    return False
                if suffix:
                    return file_path.endswith(suffix) or fnmatch.fnmatch(file_path, "*" + suffix)
                return True
        
        return fnmatch.fnmatch(file_path, pattern)
    
    def _download_repository(self, repo_name: str) -> Optional[Path]:
        """
        Download a repository as a zipball from GitHub.
        
        Args:
            repo_name: Full repository name (e.g., 'apache/ofbiz-framework').
            
        Returns:
            Path to the downloaded zip file, or None if download failed.
        """
        try:
            logger.info(f"Downloading repository: {repo_name}")
            repo = self.gh.get_repo(repo_name)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp_file:
                zip_url = repo.get_archive_link("zipball")
                import urllib.request
                
                urllib.request.urlretrieve(zip_url, tmp_file.name)
                return Path(tmp_file.name)
                
        except Exception as e:
            logger.error(f"Failed to download {repo_name}: {e}")
            return None
    
    def _extract_java_files(self, zip_path: Path, repo_name: str) -> List[Dict[str, Any]]:
        """
        Extract Java files from a repository zipball.
        
        Args:
            zip_path: Path to the repository zip file.
            repo_name: Full repository name.
            
        Returns:
            List of document dictionaries containing file info and content.
        """
        documents = []
        
        try:
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                # Get the root directory name from the zip
                zip_contents = zip_ref.namelist()
                if not zip_contents:
                    return documents
                
                # Find the root folder (usually repo-name-commit_hash)
                root_folder = zip_contents[0].split("/")[0]
                
                for file_info in zip_ref.infolist():
                    if file_info.is_dir():
                        continue
                    
                    # Get relative path without the root folder
                    file_path = "/".join(file_info.filename.split("/")[1:])
                    
                    if not file_path or not self._should_include_file(file_path, repo_name):
                        continue
                    
                    # Skip large files
                    if file_info.file_size > self.max_file_size_bytes:
                        logger.debug(f"Skipping large file: {file_path} ({file_info.file_size} bytes)")
                        continue
                    
                    try:
                        content = zip_ref.read(file_info.filename).decode("utf-8", errors="ignore")
                        
                        if not content.strip():
                            continue
                        
                        documents.append({
                            "repo": repo_name,
                            "file_path": file_path,
                            "content": content,
                            "size_bytes": file_info.file_size,
                            "language": "java"
                        })
                        
                    except Exception as e:
                        logger.warning(f"Failed to read {file_path} in {repo_name}: {e}")
                        
        except Exception as e:
            logger.error(f"Failed to extract {zip_path}: {e}")
        
        finally:
            # Clean up temp file
            try:
                zip_path.unlink()
            except Exception:
                pass
        
        return documents
    
    def _compute_embeddings_batched(self, texts: List[str]) -> np.ndarray:
        """
        Compute embeddings in batches to optimize memory usage.
        
        Args:
            texts: List of text strings to embed.
            
        Returns:
            Numpy array of embeddings with shape (n_texts, embedding_dim).
        """
        all_embeddings = []
        
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Computing embeddings"):
            batch = texts[i:i + self.batch_size]
            batch_embeddings = self.model.encode(
                batch,
                convert_to_numpy=True,
                show_progress_bar=False
            )
            
            # Normalize embeddings for cosine similarity (L2 normalization)
            if self.tech_config["normalize_embeddings"]:
                norms = np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1  # Avoid division by zero
                batch_embeddings = batch_embeddings / norms
            
            all_embeddings.append(batch_embeddings)
        
        return np.vstack(all_embeddings).astype(np.float32)
    
    def build_index(self) -> Tuple[faiss.Index, Dict[str, Any]]:
        """
        Build the FAISS index from all configured repositories.
        
        Returns:
            Tuple of (FAISS index, metadata dictionary).
        """
        all_repos = (
            self.config["repositories"]["critical"] +
            self.config["repositories"]["enterprise"] +
            self.config["repositories"]["jvm_internals"]
        )
        
        logger.info(f"Processing {len(all_repos)} repositories")
        
        # Collect all documents
        for repo_name in tqdm(all_repos, desc="Downloading repositories"):
            zip_path = self._download_repository(repo_name)
            if zip_path:
                docs = self._extract_java_files(zip_path, repo_name)
                self.documents.extend(docs)
                logger.info(f"Extracted {len(docs)} Java files from {repo_name}")
        
        if not self.documents:
            raise ValueError("No Java files were extracted from any repository")
        
        logger.info(f"Total documents to index: {len(self.documents)}")
        
        # Prepare texts for embedding (combine file path and content for context)
        texts = [
            f"{doc['file_path']}\n{doc['content'][:2000]}"  # Limit context for embedding
            for doc in self.documents
        ]
        
        # Compute embeddings
        embeddings = self._compute_embeddings_batched(texts)
        
        # Build FAISS index with Inner Product (equivalent to cosine similarity with normalized vectors)
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(embeddings)
        
        # Prepare metadata
        metadata = {
            "documents": self.documents,
            "config": self.config,
            "model_name": self.model_name,
            "embedding_dim": self.embedding_dim,
            "created_at": datetime.utcnow().isoformat(),
            "total_documents": len(self.documents)
        }
        
        return index, metadata
    
    def save_index(self, index: faiss.Index, metadata: Dict[str, Any]) -> Path:
        """
        Save the FAISS index and compressed metadata to disk.
        
        Args:
            index: The FAISS index to save.
            metadata: Metadata dictionary to compress and save.
            
        Returns:
            Path to the output directory.
        """
        # Save FAISS index
        index_path = self.output_dir / "java_code.index"
        faiss.write_index(index, str(index_path))
        logger.info(f"Saved FAISS index to {index_path}")
        
        # Save compressed metadata
        metadata_path = self.output_dir / "metadata.json.gz"
        with gzip.open(metadata_path, "wt", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved compressed metadata to {metadata_path}")
        
        # Save statistics
        stats = {
            "total_documents": metadata["total_documents"],
            "embedding_dim": metadata["embedding_dim"],
            "model_name": metadata["model_name"],
            "created_at": metadata["created_at"],
            "repositories_indexed": list(set(doc["repo"] for doc in metadata["documents"]))
        }
        
        stats_path = self.output_dir / "index_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Saved statistics to {stats_path}")
        
        return self.output_dir
    
    def run(self) -> Path:
        """
        Execute the full indexing pipeline.
        
        Returns:
            Path to the output directory containing the index and metadata.
        """
        logger.info("Starting Java Code Indexer")
        index, metadata = self.build_index()
        output_path = self.save_index(index, metadata)
        logger.info(f"Indexing complete. Output saved to {output_path}")
        return output_path


def main() -> None:
    """Main entry point for the indexer script."""
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description="Java Code Indexer")
    parser.add_argument(
        "--config",
        type=str,
        default="config/repos.json",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Output directory for index and metadata"
    )
    parser.add_argument(
        "--github-token",
        type=str,
        default=os.environ.get("GITHUB_TOKEN"),
        help="GitHub personal access token (or set GITHUB_TOKEN env var)"
    )
    
    args = parser.parse_args()
    
    indexer = JavaCodeIndexer(
        config_path=args.config,
        output_dir=args.output,
        github_token=args.github_token
    )
    
    try:
        indexer.run()
    except Exception as e:
        logger.error(f"Indexing failed: {e}")
        raise


if __name__ == "__main__":
    main()
