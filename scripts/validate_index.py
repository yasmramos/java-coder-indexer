#!/usr/bin/env python3
"""
Index Validation Script - Verifies integrity of generated FAISS indices.

This script performs comprehensive validation checks on the generated index:
- Consistency between FAISS vectors and metadata documents
- Correct embedding dimension (384 for all-MiniLM-L6-v2)
- Functional search test with random queries

Author: yasmramos
License: MIT
"""

import gzip
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


class IndexValidator:
    """
    Validates the integrity and correctness of a Java Code FAISS index.
    """
    
    EXPECTED_EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 dimension
    
    def __init__(self, index_dir: str) -> None:
        """
        Initialize the validator.
        
        Args:
            index_dir: Directory containing the FAISS index and metadata files.
        """
        self.index_dir = Path(index_dir)
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.info: List[str] = []
    
    def _load_index(self) -> Tuple[faiss.Index, Dict[str, Any]]:
        """Load the FAISS index and metadata."""
        # Load FAISS index
        index_path = self.index_dir / "java_code.index"
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        
        index = faiss.read_index(str(index_path))
        logger.info(f"Loaded FAISS index from {index_path}")
        
        # Load metadata
        metadata_path = self.index_dir / "metadata.json.gz"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found at {metadata_path}")
        
        with gzip.open(metadata_path, "rt", encoding="utf-8") as f:
            metadata = json.load(f)
        logger.info(f"Loaded metadata from {metadata_path}")
        
        return index, metadata
    
    def validate_vector_document_consistency(self, index: faiss.Index, 
                                            metadata: Dict[str, Any]) -> bool:
        """
        Verify that the number of vectors matches the number of documents.
        
        Args:
            index: The FAISS index.
            metadata: The metadata dictionary.
            
        Returns:
            True if consistent, False otherwise.
        """
        n_vectors = index.ntotal
        n_documents = len(metadata["documents"])
        
        self.info.append(f"FAISS vectors: {n_vectors}")
        self.info.append(f"Metadata documents: {n_documents}")
        
        if n_vectors != n_documents:
            error_msg = f"Mismatch: {n_vectors} vectors vs {n_documents} documents"
            self.errors.append(error_msg)
            logger.error(error_msg)
            return False
        
        logger.info("✓ Vector-document count is consistent")
        return True
    
    def validate_embedding_dimension(self, index: faiss.Index) -> bool:
        """
        Verify that embeddings have the correct dimension.
        
        Args:
            index: The FAISS index.
            
        Returns:
            True if dimension is correct, False otherwise.
        """
        actual_dim = index.d
        
        self.info.append(f"Embedding dimension: {actual_dim}")
        
        if actual_dim != self.EXPECTED_EMBEDDING_DIM:
            error_msg = (
                f"Unexpected embedding dimension: {actual_dim} "
                f"(expected {self.EXPECTED_EMBEDDING_DIM})"
            )
            self.errors.append(error_msg)
            logger.error(error_msg)
            return False
        
        logger.info(f"✓ Embedding dimension is correct ({actual_dim})")
        return True
    
    def validate_metadata_structure(self, metadata: Dict[str, Any]) -> bool:
        """
        Verify that metadata has all required fields.
        
        Args:
            metadata: The metadata dictionary.
            
        Returns:
            True if structure is valid, False otherwise.
        """
        required_fields = ["documents", "model_name", "embedding_dim", "created_at"]
        
        missing_fields = [f for f in required_fields if f not in metadata]
        
        if missing_fields:
            error_msg = f"Missing required metadata fields: {missing_fields}"
            self.errors.append(error_msg)
            logger.error(error_msg)
            return False
        
        # Validate document structure
        if not isinstance(metadata["documents"], list):
            error_msg = "Metadata 'documents' field is not a list"
            self.errors.append(error_msg)
            logger.error(error_msg)
            return False
        
        if len(metadata["documents"]) > 0:
            sample_doc = metadata["documents"][0]
            doc_required_fields = ["repo", "file_path", "content", "size_bytes"]
            
            missing_doc_fields = [
                f for f in doc_required_fields if f not in sample_doc
            ]
            
            if missing_doc_fields:
                error_msg = f"Documents missing required fields: {missing_doc_fields}"
                self.errors.append(error_msg)
                logger.error(error_msg)
                return False
        
        logger.info("✓ Metadata structure is valid")
        return True
    
    def validate_search_functionality(self, index: faiss.Index, 
                                      metadata: Dict[str, Any]) -> bool:
        """
        Perform a functional search test with synthetic queries.
        
        Args:
            index: The FAISS index.
            metadata: The metadata dictionary.
            
        Returns:
            True if search works correctly, False otherwise.
        """
        try:
            from sentence_transformers import SentenceTransformer
            
            model_name = metadata["model_name"]
            logger.info(f"Loading model {model_name} for search test...")
            model = SentenceTransformer(model_name)
            
            # Test queries relevant to Java/JVM development
            test_queries = [
                "concurrent hashmap implementation",
                "dependency injection pattern",
                "bytecode manipulation ASM",
                "GraalVM native image configuration",
                "lock-free data structures"
            ]
            
            # Also add a random query based on actual content
            if len(metadata["documents"]) > 0:
                random_doc = random.choice(metadata["documents"])
                # Extract a few words from the file path as a query
                path_parts = random_doc["file_path"].replace(".java", "").split("/")
                if len(path_parts) > 0:
                    test_queries.append(f"{path_parts[-1]} java class")
            
            all_passed = True
            
            for query in test_queries:
                # Compute query embedding
                query_embedding = model.encode([query], convert_to_numpy=True)
                
                # Normalize
                norms = np.linalg.norm(query_embedding, axis=1, keepdims=True)
                norms[norms == 0] = 1
                query_embedding = query_embedding / norms
                query_embedding = query_embedding.astype(np.float32)
                
                # Search
                k = min(3, index.ntotal)
                scores, indices = index.search(query_embedding, k)
                
                # Validate results
                if len(indices[0]) == 0:
                    error_msg = f"Search returned no results for query: {query}"
                    self.errors.append(error_msg)
                    logger.error(error_msg)
                    all_passed = False
                    continue
                
                # Check that indices are valid
                for idx in indices[0]:
                    if idx < 0 or idx >= len(metadata["documents"]):
                        error_msg = f"Invalid index {idx} returned for query: {query}"
                        self.errors.append(error_msg)
                        logger.error(error_msg)
                        all_passed = False
                        break
                
                # Check scores are reasonable (normalized vectors should give scores ~0-1)
                for score in scores[0]:
                    if score < -1.0 or score > 1.1:  # Small tolerance for floating point
                        warning_msg = (
                            f"Unusual score {score} for query: {query}. "
                            "This may indicate unnormalized vectors."
                        )
                        self.warnings.append(warning_msg)
                        logger.warning(warning_msg)
            
            if all_passed:
                logger.info(f"✓ Search functionality test passed ({len(test_queries)} queries)")
            
            return all_passed
            
        except ImportError:
            warning_msg = (
                "sentence-transformers not available, skipping search functionality test"
            )
            self.warnings.append(warning_msg)
            logger.warning(warning_msg)
            return True  # Don't fail validation due to missing optional dependency
        except Exception as e:
            error_msg = f"Search functionality test failed: {e}"
            self.errors.append(error_msg)
            logger.error(error_msg)
            return False
    
    def validate_file_integrity(self) -> bool:
        """
        Verify that all required files exist and are readable.
        
        Returns:
            True if all files are present and readable, False otherwise.
        """
        required_files = [
            "java_code.index",
            "metadata.json.gz",
            "index_stats.json"
        ]
        
        all_present = True
        
        for filename in required_files:
            filepath = self.index_dir / filename
            if not filepath.exists():
                error_msg = f"Required file missing: {filename}"
                self.errors.append(error_msg)
                logger.error(error_msg)
                all_present = False
            elif not filepath.is_file():
                error_msg = f"Path is not a file: {filename}"
                self.errors.append(error_msg)
                logger.error(error_msg)
                all_present = False
            else:
                # Try to read the file
                try:
                    if filename.endswith(".gz"):
                        with gzip.open(filepath, "rt", encoding="utf-8") as f:
                            f.read(1024)  # Read first KB
                    else:
                        with open(filepath, "rb") as f:
                            f.read(1024)
                    
                    logger.info(f"✓ File readable: {filename}")
                except Exception as e:
                    error_msg = f"Failed to read {filename}: {e}"
                    self.errors.append(error_msg)
                    logger.error(error_msg)
                    all_present = False
        
        return all_present
    
    def run_validation(self) -> Dict[str, Any]:
        """
        Run all validation checks.
        
        Returns:
            Dictionary with validation results.
        """
        logger.info("Starting index validation...")
        
        try:
            index, metadata = self._load_index()
        except FileNotFoundError as e:
            return {
                "valid": False,
                "errors": [str(e)],
                "warnings": [],
                "info": []
            }
        
        # Run all validations
        checks = [
            ("File Integrity", self.validate_file_integrity),
            ("Vector-Document Consistency", lambda: self.validate_vector_document_consistency(index, metadata)),
            ("Embedding Dimension", lambda: self.validate_embedding_dimension(index)),
            ("Metadata Structure", lambda: self.validate_metadata_structure(metadata)),
            ("Search Functionality", lambda: self.validate_search_functionality(index, metadata))
        ]
        
        results = {}
        for check_name, check_func in checks:
            logger.info(f"\nRunning: {check_name}")
            passed = check_func()
            results[check_name] = "PASSED" if passed else "FAILED"
        
        # Compile final report
        is_valid = len(self.errors) == 0
        
        report = {
            "valid": is_valid,
            "timestamp": str(Path.cwd()),
            "checks": results,
            "errors": self.errors,
            "warnings": self.warnings,
            "info": self.info
        }
        
        # Print summary
        print("\n" + "="*60)
        print("VALIDATION SUMMARY")
        print("="*60)
        
        for check_name, status in results.items():
            icon = "✓" if status == "PASSED" else "✗"
            print(f"{icon} {check_name}: {status}")
        
        if self.errors:
            print(f"\n❌ ERRORS ({len(self.errors)}):")
            for error in self.errors:
                print(f"  - {error}")
        
        if self.warnings:
            print(f"\n⚠️ WARNINGS ({len(self.warnings)}):")
            for warning in self.warnings:
                print(f"  - {warning}")
        
        if self.info:
            print(f"\nℹ️ INFO:")
            for info_item in self.info[:10]:  # Limit info output
                print(f"  - {info_item}")
            if len(self.info) > 10:
                print(f"  ... and {len(self.info) - 10} more")
        
        print("="*60)
        print(f"FINAL RESULT: {'✅ VALID' if is_valid else '❌ INVALID'}")
        print("="*60)
        
        return report


def main() -> None:
    """Main entry point for validation script."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Validate Java Code FAISS Index")
    parser.add_argument(
        "--index-dir",
        type=str,
        default="output",
        help="Directory containing the FAISS index and metadata"
    )
    parser.add_argument(
        "--exit-on-error",
        action="store_true",
        help="Exit with code 1 if validation fails"
    )
    
    args = parser.parse_args()
    
    validator = IndexValidator(args.index_dir)
    report = validator.run_validation()
    
    if args.exit_on_error and not report["valid"]:
        sys.exit(1)
    
    sys.exit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
