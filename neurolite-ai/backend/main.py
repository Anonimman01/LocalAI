from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import asyncio
import time

app = FastAPI(title="NeuroLite Backend")

class ChatRequest(BaseModel):
    messages: list
    temperature: float = 0.7

async def mock_neuro_inference(prompt: str, temperature: float):
    """
    Simulates text generation from PyTorch Engine,
    yielding tokens line by line like a real Local LLM.
    """
    responses = [
        "Inference initialized...",
        " Computing layers...",
        " Applying self-attention.",
        " Generated output: ",
        "Based on the input parameters,",
        " we observe the neural architecture is fully functional.",
        " The NeuroLite AI model successfully processed your request."
    ]
    
    for token in responses:
        yield f"data: {token}\n\n"
        await asyncio.sleep(0.3)
    yield "data: [DONE]\n\n"

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    last_msg = request.messages[-1].get("content", "")
    return StreamingResponse(
        mock_neuro_inference(last_msg, request.temperature), 
        media_type="text/event-stream"
    )

@app.get("/health")
def health():
    return {"status": "ok"}
