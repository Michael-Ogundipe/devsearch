"""DevSearch HTTP entry point."""

from contextlib import asynccontextmanager
from typing import Annotated, Callable, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from .service import SearchService, open_service

Backend = Literal["numpy", "faiss", "hnsw", "qdrant"]


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    top_k: int = Field(default=5, ge=1, le=100)
    backend: Backend = "numpy"
    category: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    model_config = {"extra": "forbid"}


class SearchHit(BaseModel):
    id: str
    title: str
    content: str
    category: str
    source_url: str | None = None
    score: float


class SearchResponse(BaseModel):
    query: str
    backend: Backend
    score_kind: str
    results: list[SearchHit]


def create_app(service_factory: Callable[[], SearchService] = open_service) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = service_factory()
        app.state.service = service
        try:
            yield
        finally:
            service.close()

    app = FastAPI(title="DevSearch", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        service = app.state.service
        return {
            "status": "ready",
            "documents": len(service.corpus.documents),
            "dimensions": int(service.corpus.vectors.shape[1]),
            "backends": list(service.backends),
        }

    @app.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        service = app.state.service
        try:
            results = service.search(request.query, request.top_k, request.backend, request.category)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return SearchResponse(
            query=request.query,
            backend=request.backend,
            score_kind="cosine_similarity",
            results=[
                SearchHit(
                    id=result.document.id,
                    title=result.document.title,
                    content=result.document.content,
                    category=result.document.category,
                    source_url=result.document.source_url,
                    score=result.score,
                )
                for result in results
            ],
        )

    return app


app = create_app()
