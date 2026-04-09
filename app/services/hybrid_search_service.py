import asyncio
from typing import List, Dict, Any, Optional
from app.db.vector_db import get_qdrant_client
from app.db.elasticsearch_db import get_elasticsearch_client, search_documents
from app.services.embedding_service import embed_texts
from app.core.config import settings
from app.utils.common import create_search_result, merge_search_results
from datetime import datetime

class HybridSearchService:
    """Hybrid search service combining vector and keyword search"""
    
    def __init__(self):
        self.vector_weight = settings.HYBRID_SEARCH_VECTOR_WEIGHT
        self.keyword_weight = settings.HYBRID_SEARCH_KEYWORD_WEIGHT
        self.top_k = settings.HYBRID_SEARCH_TOP_K
    
    async def search(self, query: str, search_mode: str = "hybrid", top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining vector and keyword search
        
        Args:
            query: Search query
            search_mode: "hybrid", "vector", or "keyword"
            top_k: Number of results to return (overrides config)
        
        Returns:
            List of search results with combined scores
        """
        if top_k is None:
            top_k = self.top_k
        
        if search_mode == "vector":
            return await self._vector_search_only(query, top_k)
        elif search_mode == "keyword":
            return await self._keyword_search_only(query, top_k)
        else:
            return await self._hybrid_search(query, top_k)
    
    async def _vector_search_only(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Perform vector search only"""
        try:
            query_vectors = await embed_texts([query])
            query_vector = query_vectors[0]
            
            qdrant_client = get_qdrant_client()
            response = qdrant_client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=query_vector,
                limit=top_k,
                with_payload=True
            )
            
            return [
                create_search_result(
                    content=hit.payload.get("text", ""),
                    filename=hit.payload.get("filename", "Unknown"),
                    document_id=hit.payload.get("document_id", ""),
                    chunk_id=str(hit.id),
                    metadata=hit.payload.get("meta", {}),
                    vector_score=hit.score,
                    source="vector"
                )
                for hit in response.points if hit.payload
            ]
            
        except Exception as e:
            print(f"Vector search error: {e}")
            return []
    
    async def _keyword_search_only(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Perform keyword search only"""
        try:
            es_client = get_elasticsearch_client()
            es_results = search_documents(es_client, settings.ELASTICSEARCH_INDEX, query, top_k)
            
            return [
                create_search_result(
                    content=hit.get("content", ""),
                    filename=hit.get("filename", "Unknown"),
                    document_id=hit.get("document_id", ""),
                    chunk_id=hit.get("chunk_id", ""),
                    metadata=hit.get("metadata", {}),
                    keyword_score=hit.get("_score", 0.0),
                    source="keyword"
                )
                for hit in es_results
            ]
            
        except Exception as e:
            print(f"Keyword search error: {e}")
            return []
    
    async def _hybrid_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Perform hybrid search combining both vector and keyword search"""
        vector_results, keyword_results = await asyncio.gather(
            self._vector_search_only(query, top_k),
            self._keyword_search_only(query, top_k),
            return_exceptions=True
        )
        
        # Handle exceptions
        if isinstance(vector_results, Exception):
            vector_results = []
            print(f"Vector search failed: {vector_results}")
        
        if isinstance(keyword_results, Exception):
            keyword_results = []
            print(f"Keyword search failed: {keyword_results}")
        
        # Merge and deduplicate results using common utility
        return merge_search_results(
            vector_results, 
            keyword_results, 
            self.vector_weight, 
            self.keyword_weight
        )[:top_k]

# Global service instance
hybrid_search_service = HybridSearchService()
