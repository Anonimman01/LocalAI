from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import json
import asyncio
from backend.core.config import settings

websocket_router = APIRouter()

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

manager = ConnectionManager()

@websocket_router.websocket("/chat")
async def websocket_chat(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # Initial greeting from inference engine
        await websocket.send_text(json.dumps({
            "type": "system",
            "content": f"[NeuroLite Engine v{settings.VERSION}] Connect established. VRAM allocated."
        }))
        
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            
            # In a true deployment, this would invoke `ai.inference.engine`
            # For isolated testability, we mock the local yield.
            await websocket.send_text(json.dumps({"type": "status", "content": "computing"}))
            
            # Simulate token by token generation
            response_tokens = ["I", " am", " processing", " your", " query", " locally."]
            for token in response_tokens:
                await asyncio.sleep(0.05)
                await websocket.send_text(json.dumps({
                    "type": "token",
                    "content": token
                }))
                
            await websocket.send_text(json.dumps({"type": "done"}))
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        manager.disconnect(websocket)
