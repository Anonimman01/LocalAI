from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import List

api_router = APIRouter()

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    temperature: float = 0.7
    max_tokens: int = 500

@api_router.get("/health")
async def health_check():
    return {
        "status": "online",
        "service": "NeuroLite AI API",
        "engine": "active"
    }

@api_router.get("/stats")
async def get_system_stats():
    import psutil
    memory = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(),
        "ram_gb": round(memory.used / (1024 ** 3), 2),
        "vram_gb": "N/A",  # Would use pynvml in production
        "active_models": 1
    }
