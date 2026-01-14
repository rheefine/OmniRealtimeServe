# OmniRealtimeServe

Realtime speech-to-speech (S2S) WebSocket server built around HyperCLOVAX-SEED-Omni-8B.  
It accepts 16 kHz PCM16 audio, runs the encoder -> LLM -> decoder pipeline, and streams 24 kHz PCM16 audio back to the client.

## Overview
- Event-driven WebSocket protocol with session updates, VAD, and barge-in
- Streaming audio output in 40 ms chunks
- Model preparation helper that downloads weights and builds local PT caches
- FastAPI HTTP endpoints for health checks and docs

## Architecture

```
User Audio (16 kHz PCM16)
        |
        v
WebSocket /ws
        |
        v
VAD -> Encoder -> LLM -> Decoder
        |
        v
Output Audio (24 kHz PCM16)
```

**Data Flow:** User audio -> WebSocket -> VAD -> Encoder -> LLM -> Decoder -> Output audio

## Protocol

See `protocol.md` for event schema, audio format, and timing details.

## Requirements

### Hardware
- Recommended: NVIDIA V100 32GB (or equivalent). GPU required for inference.

### Software
- CUDA 12.1+
- Python 3.10 (>=3.10,<3.11)
- uv (or conda)

## Quick Start

### Step 1: Clone and Setup

```bash
git clone https://github.com/rheefine/OmnieRealtimeServe.git
cd OmnieRealtimeServe
```

### Step 2: Install Dependencies

```bash
make install
# or: make install-conda
```

### Step 3: Download and Prepare Models

```bash
make prepare-models
# or: make prepare-models-conda
```

### Step 4: Run the Server

```bash
make serve
# or: make serve-conda
```

You can override the host and port:

```bash
make serve HOST=0.0.0.0 PORT=8000
```

## Endpoints

- WebSocket: `ws://<host>:<port>/ws` (alias: `/realtime`)
- HTTP: `GET /` (info), `GET /health` (pipeline status), `GET /docs` (Swagger UI)

## Client Examples

### Browser Client

Open `example/client_example.html` in a browser, update the WS URL, connect, and start the mic.


## Configuration

The two most important knobs live in `app/config.py`:
- `default_instructions`: system prompt that guides response style/behavior.
- `AUDIO_ONLY_OUTPUT`: when `True`, force audio-only output (no assistant transcript).

Environment variables use the `S2S_` prefix (see `app/config.py`). Common options:
- `S2S_DEFAULT_INSTRUCTIONS`
- `S2S_HOST`, `S2S_PORT`, `S2S_WS_PATH`
- `S2S_DEFAULT_VOICE` (voices: `fkms`, `mhwj`)

## Reference

[OmniServe](https://github.com/NAVER-Cloud-HyperCLOVA-X/OmniServe)
