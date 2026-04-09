"""
Application constants and configuration
"""

# File processing constants
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md", ".pdf"}

# Chunking constants
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

# Search constants
DEFAULT_TOP_K = 5
DEFAULT_VECTOR_WEIGHT = 0.7
DEFAULT_KEYWORD_WEIGHT = 0.3

# Response templates
ERROR_MESSAGES = {
    "no_api_key": "Service unavailable. Please configure API key.",
    "no_content": "No content found.",
    "invalid_file": "Invalid file format.",
    "processing_failed": "Processing failed. Please try again."
}

SUCCESS_MESSAGES = {
    "file_processed": "File processed successfully.",
    "query_executed": "Query executed successfully.",
    "operation_completed": "Operation completed successfully."
}
