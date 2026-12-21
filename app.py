"""FastAPI backend: serves the chat widget and the POST /chat turn endpoint.

The web UI's right-hand trace panel shows the routed intent, each tool call with
its arguments and result, and the supervisor's Grounded/Escalated verdict, so
every turn is auditable while you talk to the agent.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bookkeeper.memory import STORE
from bookkeeper.orchestrator import handle_turn

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Bookkeeper")


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.post("/chat")
def chat(req: ChatRequest, response: Response) -> dict:
    """Process one customer turn and return the reply plus the trust panel data.

    A failed turn (model outage, missing or invalid key) returns 503 with the error.
    """
    result = handle_turn(req.session_id, req.message)
    if result["status"] == "Error":
        response.status_code = 503
    return result


@app.post("/reset")
def reset(req: ChatRequest) -> dict:
    """Clear a session so a conversation can start fresh."""
    STORE.reset(req.session_id)
    return {"ok": True}


@app.get("/")
def index() -> FileResponse:
    """Serve the single-page chat widget."""
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import os
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )
