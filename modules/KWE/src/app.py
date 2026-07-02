"""
FastAPI REST API for keyword extraction
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from typing import List
import uuid

from .kwe_types import ExtractRequest, ExtractionOutput, Document
from .config import load_config, settings
from .service import KeywordExtractionService

# Initialize FastAPI app
app = FastAPI(
    title="Keyword Extraction API",
    description="Extract keywords and key phrases from Russian scientific texts",
    version="0.1.0"
)

# Global service instance (initialized on startup)
extraction_service: KeywordExtractionService = None


@app.on_event("startup")
async def startup_event():
    """Initialize service on startup"""
    global extraction_service
    config = load_config()
    extraction_service = KeywordExtractionService(config)
    print("Keyword Extraction Service initialized")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Keyword Extraction API",
        "version": "0.1.0",
        "status": "ready"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "keyword-extraction",
        "models_loaded": extraction_service is not None
    }


@app.post("/extract", response_model=ExtractionOutput)
async def extract_keywords(request: ExtractRequest):
    """
    Extract keywords from a single document
    
    Args:
        request: Extract request with document text
        
    Returns:
        ExtractionOutput with keywords and metadata
    """
    try:
        # Generate doc_id if not provided
        doc_id = request.doc_id or str(uuid.uuid4())
        
        # Create document
        doc = Document(
            doc_id=doc_id,
            text=request.text,
            meta=request.meta or {}
        )
        
        # Extract keywords
        result = extraction_service.extract(doc, request.config_overrides)
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/bulk")
async def extract_bulk(requests: List[ExtractRequest]):
    """
    Extract keywords from multiple documents
    
    Args:
        requests: List of extract requests
        
    Returns:
        List of extraction outputs
    """
    try:
        results = []
        
        for req in requests:
            doc_id = req.doc_id or str(uuid.uuid4())
            doc = Document(
                doc_id=doc_id,
                text=req.text,
                meta=req.meta or {}
            )
            
            result = extraction_service.extract(doc, req.config_overrides)
            results.append(result)
        
        return {"results": results, "total": len(results)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/config")
async def get_config():
    """Get current configuration"""
    return extraction_service.config.model_dump()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)