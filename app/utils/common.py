"""
Common utilities and shared logic
"""
import hashlib
import re
from typing import List, Dict, Any, Optional, Union
from datetime import datetime


def get_content_hash(content: str) -> str:
    """Generate hash for content deduplication"""
    content_sample = content[:100].strip().lower()
    return hashlib.md5(content_sample.encode()).hexdigest()


def clean_llm_response(response: str) -> str:
    """Clean LLM response by removing control characters and extra spaces"""
    if not response:
        return ""
    
    # Remove control characters and special Unicode characters
    cleaned = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', response)
    # Remove multiple consecutive spaces
    cleaned = re.sub(r'\s+', ' ', cleaned)
    
    return cleaned.strip()


def extract_text_content(result) -> str:
    """
    Extract clean text from MCP result.
    Handles TextContent, list of TextContent, or regular string.
    """
    if isinstance(result, list):
        texts = []
        for item in result:
            if hasattr(item, 'text'):
                texts.append(item.text)
            elif isinstance(item, str):
                texts.append(item)
        return "\n".join(texts) if texts else str(result)
    
    # If it's a TextContent object
    if hasattr(result, 'text'):
        return result.text
    
    # If it's a string
    if isinstance(result, str):
        return result
    
    # Default
    return str(result)


def create_search_result(
    content: str,
    filename: str,
    document_id: str = "",
    chunk_id: str = "",
    metadata: Optional[Dict] = None,
    vector_score: float = 0.0,
    keyword_score: float = 0.0,
    source: str = "unknown"
) -> Dict[str, Any]:
    """Create standardized search result dictionary"""
    return {
        "content": content,
        "filename": filename,
        "document_id": document_id,
        "chunk_id": chunk_id,
        "metadata": metadata or {},
        "timestamp": datetime.utcnow().isoformat(),
        "vector_score": vector_score,
        "keyword_score": keyword_score,
        "combined_score": max(vector_score, keyword_score),
        "source": source
    }


def calculate_combined_score(
    vector_score: float,
    keyword_score: float,
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3
) -> float:
    """Calculate weighted combined relevance score"""
    if vector_score == 0:
        return keyword_score
    if keyword_score == 0:
        return vector_score
    
    return (vector_score * vector_weight) + (keyword_score * keyword_weight)


def merge_search_results(
    vector_results: List[Dict],
    keyword_results: List[Dict],
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3
) -> List[Dict[str, Any]]:
    """Merge and deduplicate results from vector and keyword searches"""
    seen_content = set()
    merged_results = []
    
    # Process vector results first
    for result in vector_results:
        content_hash = get_content_hash(result["content"])
        if content_hash not in seen_content:
            seen_content.add(content_hash)
            merged_results.append(result)
    
    # Process keyword results
    for result in keyword_results:
        content_hash = get_content_hash(result["content"])
        if content_hash not in seen_content:
            seen_content.add(content_hash)
            merged_results.append(result)
        else:
            # Update existing result with keyword score if higher
            for existing in merged_results:
                if get_content_hash(existing["content"]) == content_hash:
                    existing["keyword_score"] = max(existing["keyword_score"], result["keyword_score"])
                    existing["combined_score"] = calculate_combined_score(
                        existing["vector_score"], existing["keyword_score"], vector_weight, keyword_weight
                    )
                    existing["source"] = "hybrid"
                    break
    
    # Calculate combined scores for all results
    for result in merged_results:
        result["combined_score"] = calculate_combined_score(
            result["vector_score"], result["keyword_score"], vector_weight, keyword_weight
        )
        if result["vector_score"] > 0 and result["keyword_score"] > 0:
            result["source"] = "hybrid"
    
    # Sort by combined score
    merged_results.sort(key=lambda x: x["combined_score"], reverse=True)
    return merged_results


def safe_get_nested(data: Dict, keys: List[str], default: Any = None) -> Any:
    """Safely get nested dictionary values"""
    for key in keys:
        if isinstance(data, dict) and key in data:
            data = data[key]
        else:
            return default
    return data


def validate_file_extension(filename: str, allowed_extensions: set) -> bool:
    """Validate file extension against allowed set"""
    if not filename:
        return False
    extension = filename.lower().split('.')[-1] if '.' in filename else ''
    return extension in allowed_extensions


def create_error_response(message: str, details: Optional[str] = None) -> Dict[str, Any]:
    """Create standardized error response"""
    response = {"error": True, "message": message}
    if details:
        response["details"] = details
    return response


def create_success_response(data: Any, message: str = "Success") -> Dict[str, Any]:
    """Create standardized success response"""
    return {
        "success": True,
        "message": message,
        "data": data
    }
