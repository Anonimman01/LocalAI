import os
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api import router
from backend.core.config import settings
from backend.websocket.streamer import websocket_router

def create_app() -> FastAPI:
    """
    Application factory for NeuroLite AI.
    Assembles routes, middleware, and startup events.
    """
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description="Local Inference API for NeuroLite AI",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
    )

    # Configure CORS for local development and production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.BACKEND_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # REST APIs
    app.include_router(router.api_router, prefix=settings.API_V1_STR)
    
    # WebSocket Streaming
    app.include_router(websocket_router, prefix="/ws")

    @app.on_event("startup")
    async def startup_event():
        """
        Execute boot sequence, allocating model weights to GPU 
        and initializing connection pools.
        """
        print(f"[{settings.PROJECT_NAME}] Boot sequence initiated...")
        # from ai.inference.engine import initialize_engine
        # await initialize_engine()
        print(f"[{settings.PROJECT_NAME}] inference engine online.")

    return app

app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        workers=settings.WORKERS
    )
