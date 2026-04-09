from typing import Dict

from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, Body, HTTPException, WebSocket, WebSocketDisconnect
from .agents.graph import graph
from app.api.routes import router as api_router
from app.api.graph import router as graph_router
from app.core.logging import setup_logger
from app.services.mcp_service import discover_mcp_tools
from .orchestrator.orchestrator import orchestrator
from .orchestrator.schemas import OrchestrationRequest, OrchestrationResponse
import uuid
import json

logger = setup_logger(__name__)

app = FastAPI(title="RAG AI System")

from app.services.user_mcp_service import user_mcp_service

# Single-tenant instance id (no per-user persistence)
APP_INSTANCE_ID = "default"


class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[session_id] = websocket

    def disconnect(self, session_id: str):
        if session_id in self.active_connections:
            del self.active_connections[session_id]

    async def send_personal_message(self, message: str, session_id: str):
        if session_id in self.active_connections:
            websocket = self.active_connections[session_id]
            await websocket.send_text(message)

    async def broadcast_to_session(self, message: str, session_id: str):
        await self.send_personal_message(message, session_id)


manager = ConnectionManager()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
app.include_router(graph_router, prefix="/api/graph", tags=["graph"])


@app.get("/")
async def health():
    return {"status": "ok"}


@app.on_event("startup")
async def on_startup():
    logger.info("Starting RAG AI System")


@app.post("/deploy-mcp")
async def deploy_mcp(config: dict = Body(...)):
    user_mcp_service.set_config(APP_INSTANCE_ID, config)

    try:
        tools = await discover_mcp_tools(config)
        user_mcp_service.set_tools(APP_INSTANCE_ID, tools)
        logger.info("Discovered %s MCP tools", len(tools))
    except Exception as e:
        logger.error("Failed to discover MCP tools: %s", e)
        if config.get("main_tool"):
            user_mcp_service.set_tools(
                APP_INSTANCE_ID,
                {
                    config["main_tool"]: {
                        "description": f"Main tool: {config['main_tool']}",
                        "schema": {"type": "object", "properties": {}},
                        "server_config": config,
                    }
                },
            )

    tools = user_mcp_service.get_tools(APP_INSTANCE_ID) or {}
    return {
        "status": "MCP Server Configured",
        "tools": list(tools.keys()),
        "tool_details": {
            name: {"description": info["description"]}
            for name, info in tools.items()
        },
    }


@app.post("/chat")
async def chat(
    message: str = Body(...),
    thread_id: str = Body(None),
):
    uid = APP_INSTANCE_ID
    tid = thread_id or str(uuid.uuid4())

    inputs = {
        "messages": [{"role": "user", "content": message}],
        "mcp_config": user_mcp_service.get_config(uid) or {},
        "mcp_tools": user_mcp_service.get_tools(uid) or {},
        "user_id": uid,
        "thread_id": tid,
        "filesystem_root": f"user_data/{uid}",
    }

    config = {
        "thread_id": tid,
        "user_id": uid,
    }

    result = await graph.ainvoke(inputs, config=config)
    response_content = result["messages"][-1]["content"]

    return {
        "response": response_content,
        "thread_id": tid,
        "conversation_id": tid,
    }


@app.get("/mcp-servers")
async def get_mcp_servers():
    config = user_mcp_service.get_config(APP_INSTANCE_ID) or {}
    tools = user_mcp_service.get_tools(APP_INSTANCE_ID) or {}

    if config and "name" in config:
        return {
            "servers": [config["name"]],
            "tools": list(tools.keys()),
            "tool_details": {
                name: {"description": info["description"]}
                for name, info in tools.items()
            },
        }
    return {"servers": [], "tools": []}


@app.post("/orchestrate")
async def start_orchestration(request: OrchestrationRequest):
    """Start a new multi-agent orchestration session"""
    try:
        session = await orchestrator.start_session(
            goal=request.goal,
            preferred_agents=request.preferred_agents,
        )

        await manager.broadcast_to_session(
            json.dumps(
                {
                    "type": "session_started",
                    "session_id": session.id,
                    "status": session.status.value,
                    "goal": session.goal,
                }
            ),
            session.id,
        )

        return {
            "session_id": session.id,
            "status": session.status.value,
            "goal": session.goal,
            "created_at": session.created_at.isoformat(),
        }
    except Exception as e:
        logger.error("Failed to start orchestration: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/orchestrate/{session_id}")
async def get_orchestration_status(session_id: str):
    """Get the status of an orchestration session"""
    session = orchestrator.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if not session.tasks:
        progress = 0.0
    else:
        completed_tasks = len(
            [t for t in session.tasks if t.status.value == "completed"]
        )
        progress = completed_tasks / len(session.tasks)

    return OrchestrationResponse(
        session_id=session.id,
        status=session.status,
        tasks=session.tasks,
        shared_context=session.shared_context,
        progress=progress,
    ).dict()


@app.post("/orchestrate/{session_id}/pause")
async def pause_orchestration(session_id: str):
    """Pause an orchestration session"""
    session = orchestrator.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if session.status.value in ["executing", "planning"]:
        session.status = "paused"

        await manager.broadcast_to_session(
            json.dumps(
                {
                    "type": "session_paused",
                    "session_id": session_id,
                    "status": "paused",
                }
            ),
            session_id,
        )

        return {"status": "paused"}
    raise HTTPException(status_code=400, detail="Cannot pause session in current state")


@app.post("/orchestrate/{session_id}/resume")
async def resume_orchestration(session_id: str):
    """Resume a paused orchestration session"""
    session = orchestrator.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if session.status.value == "paused":
        session.status = "executing"

        await manager.broadcast_to_session(
            json.dumps(
                {
                    "type": "session_resumed",
                    "session_id": session_id,
                    "status": "executing",
                }
            ),
            session_id,
        )

        return {"status": "executing"}
    raise HTTPException(status_code=400, detail="Cannot resume session in current state")


@app.get("/orchestrate")
async def list_orchestration_sessions():
    """List orchestration sessions (in-memory)."""
    sessions = orchestrator.list_sessions()
    return {
        "sessions": [
            {
                "id": session.id,
                "goal": session.goal,
                "status": session.status.value,
                "created_at": session.created_at.isoformat(),
                "task_count": len(session.tasks),
            }
            for session in sessions
        ]
    }


@app.get("/agents")
async def list_available_agents():
    """List all available agents and their capabilities"""
    agents = orchestrator.registry.list_agents()
    return {
        "agents": [
            {
                "type": agent.agent_type.value,
                "name": agent.name,
                "description": agent.description,
                "can_run_parallel": agent.can_run_parallel,
                "estimated_duration": agent.estimated_duration,
            }
            for agent in agents
        ]
    }


@app.websocket("/ws/orchestrate/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time orchestration updates"""
    await manager.connect(websocket, session_id)
    try:
        while True:
            data = await websocket.receive_text()

            try:
                message = json.loads(data)
                if message.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except json.JSONDecodeError:
                pass

    except WebSocketDisconnect:
        manager.disconnect(session_id)
    except Exception as e:
        logger.error("WebSocket error for session %s: %s", session_id, e)
        manager.disconnect(session_id)
