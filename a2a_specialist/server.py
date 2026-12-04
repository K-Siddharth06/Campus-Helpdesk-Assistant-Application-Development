"""Separate OS process A2A Protocol server on port 8100 for CAMPUSOS Policy Specialist."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from a2a.server.request_handlers import DefaultRequestHandler  # noqa: E402
from a2a.server.request_handlers.response_helpers import agent_card_to_dict  # noqa: E402
from a2a.server.routes import (  # noqa: E402
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore  # noqa: E402
from a2a.types.a2a_pb2 import (  # noqa: E402
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentProvider,
    AgentSkill,
)
from a2a.utils.constants import PROTOCOL_VERSION_1_0, TransportProtocol  # noqa: E402

from a2a_specialist.executor import CampusPolicySpecialistExecutor  # noqa: E402
from config import Settings, get_settings  # noqa: E402

logging.basicConfig(level=logging.INFO)


def build_agent_card(base_url: str) -> AgentCard:
    return AgentCard(
        name="Campus Helpdesk Policy Specialist Agent",
        description=(
            "Separate-process A2A specialist that inspects policy versions, publication/effective dates, "
            "and numeric/eligibility clauses to detect circular conflicts and missing evidence."
        ),
        version="2.0.0",
        provider=AgentProvider(organization="Campus Helpdesk Assistant", url=base_url),
        supported_interfaces=[
            AgentInterface(
                url=base_url.rstrip("/") + "/",
                protocol_binding=TransportProtocol.JSONRPC.value,
                protocol_version=PROTOCOL_VERSION_1_0,
            )
        ],
        capabilities=AgentCapabilities(streaming=False, push_notifications=False, extended_agent_card=False),
        default_input_modes=["application/json", "text/plain"],
        default_output_modes=["application/json", "text/plain"],
        skills=[
            AgentSkill(
                id="campusos-policy-conflict-audit",
                name="Campus Policy & Version Conflict Audit",
                description="Audits attendance, exam, fee, and library rules across policy versions.",
                tags=["attendance", "examination", "fees", "library", "conflict-detection"],
                examples=["Compare Attendance_Policy_2025.pdf vs Attendance_Policy_2026.pdf for 72% attendance."],
            )
        ],
    )


def create_a2a_app(settings: Settings | None = None, llm: Any | None = None) -> FastAPI:
    cfg = settings or get_settings()
    base_url = cfg.a2a_specialist_url.rstrip("/")
    card = build_agent_card(base_url)

    handler = DefaultRequestHandler(
        agent_executor=CampusPolicySpecialistExecutor(llm=llm),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    app = FastAPI(title="Campus Helpdesk A2A Policy Specialist Server", version="2.0.0")

    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(request_handler=handler, rpc_url="/", enable_v0_3_compat=True),
    )

    @app.get("/.well-known/agent.json", tags=["A2A: Agent Card"])
    async def legacy_agent_card() -> JSONResponse:
        return JSONResponse(content=agent_card_to_dict(card))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "campus-helpdesk-a2a-specialist",
            "agent_name": card.name,
            "port": cfg.a2a_specialist_port,
            "url": base_url,
        }

    return app


app = create_a2a_app()


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run(
        "a2a_specialist.server:app",
        host=cfg.a2a_specialist_host,
        port=cfg.a2a_specialist_port,
        reload=False,
    )
