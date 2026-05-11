# NeuroLite AI Engine

NeuroLite AI is a production-grade, local-first Large Language Model inference platform and architectural reference. It features a complete custom PyTorch decoder-only transformer architecture, streaming token generation via WebSockets, and a modern, high-performance UI.

This project was built from scratch to demonstrate full-stack AI platform engineering.

![NeuroLite Chat Interface](https://via.placeholder.com/1200x600?text=NeuroLite+AI+Interface)

## Core Architecture

NeuroLite is composed of three cleanly separated systems:

1. **AI Engine (`/ai`)**: A strict PyTorch implementation of the GPT-style Transformer. Includes custom Multi-Head Self Attention, LayerNorm sequences, BPE Tokenizer logic, and a dynamic inference loop providing token-by-token Yield streams.
2. **Backend Services (`/backend`)**: A scalable FastAPI architecture routing HTTP and WebSocket requests, handling authentication, and passing token streams directly from the GPU/CPU to connected clients asynchronously.
3. **Frontend Application**: A responsive, dark-mode terminal-inspired React application featuring Framer Motion animations, real-time Markdown rendering, and strict architecture-view controls.

### Flow Diagram

```mermaid
graph TD;
    Client[React Frontend] -->|WebSocket| Streamer[FastAPI WebSocket Manager]
    Client -->|HTTP| REST[FastAPI REST Router]
    Streamer --> Engine[Inference Engine .generate_stream]
    Engine --> Model[NeuroLite Transformer PyTorch]
    Model --> Engine
    Engine -->|Yield Token| Streamer
```

## Features

- **Live Token Streaming**: Real-time context decoding simulating ChatGPT/Claude experience.
- **Custom Tokenizer**: Byte-Pair Encoding logic implementation.
- **Hardware Agnostic**: Automatic CUDA/CPU device resolution.
- **Configurable Transformer**: Tune `num_layers`, `embed_dim`, `num_heads` easily.
- **Sampling Methods**: Supports Temperature, Top-K, and Top-P nucleus sampling.
- **Modern UI**: Polished Next.js/React interface with syntax highlighting and auto-scroll.

## Installation

### Method 1: Docker (Recommended)

1. Clone the repository
   ```bash
   git clone https://github.com/yourusername/neurolite-ai.git
   cd neurolite-ai
   ```
2. Build the cluster
   ```bash
   docker-compose up --build -d
   ```
3. Open `http://localhost:3000`

### Method 2: Local Development

**Python Backend & AI Engine**
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python backend/main.py
```

**Frontend Services**
```bash
npm install
npm run dev
```

## Structure Guidelines

- `/ai/transformer`: Contains all `nn.Module` classes (Attention, FeedForward, Blocks).
- `/ai/training`: Model trainer with mixed-precision (`torch.cuda.amp.autocast`) and gradient accumulation.
- `/backend/core`: FastAPI application factory and configuration handling (`pydantic.BaseSettings`).
- `/src`: Frontend React codebase, styled purely with Tailwind CSS.

## Roadmap & Benchmarks

- [x] Initial Decoder-only implementation
- [x] WebSockets integration
- [ ] KV Caching (In progress)
- [ ] FlashAttention integration
- [ ] Grouped-Query Attention

*Note: Training convergence benchmarks are ongoing. Current inference throughput on an RTX 3090: ~85 tokens/sec.*
