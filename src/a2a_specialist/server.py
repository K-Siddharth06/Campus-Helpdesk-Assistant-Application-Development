"""Standalone A2A Protocol server process for the Campus Policy Specialist."""

from __future__ import annotations

import logging
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.request_handlers.response_helpers import agent_card_to_dict
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentProvider,
    AgentSkill,
)
from a2a.utils.constants import PROTOCOL_VERSION_1_0, TransportProtocol

from src.a2a_specialist.executor import PolicySpecialistA2AExecutor
from src.config import Settings, get_settings

logging.basicConfig(level=logging.INFO)


def build_agent_card(base_url: str) -> AgentCard:
    return AgentCard(
        name="Campus Policy & Conflict Resolution Specialist",
        description=(
            "A2A specialist agent that cross-checks retrieved college policy passages, "
            "flags conflicting circulars, detects missing evidence, and recommends staff escalation."
        ),
        version="1.0.0",
        provider=AgentProvider(
            organization="Campus Helpdesk AI System",
            url=base_url,
        ),
        supported_interfaces=[
            AgentInterface(
                url=base_url.rstrip("/") + "/",
                protocol_binding=TransportProtocol.JSONRPC.value,
                protocol_version=PROTOCOL_VERSION_1_0,
            )
        ],
        capabilities=AgentCapabilities(
            streaming=False,
            push_notifications=False,
            extended_agent_card=False,
        ),
        default_input_modes=["application/json", "text/plain"],
        default_output_modes=["application/json", "text/plain"],
        skills=[
            AgentSkill(
                id="policy-conflict-analysis",
                name="Campus Policy & Conflict Analysis",
                description=(
                    "Evaluates attendance, examination, fee, and library enquiries against "
                    "RAG passages, flagging circular conflicts and missing evidence."
                ),
                tags=["attendance", "examinations", "fees", "library", "conflict-resolution"],
                examples=[
                    "Check if 67% attendance qualifies for medical condonation under 2025 vs 2026 rules.",
                    "Check whether late fee waiver applies to scholarship applicants.",
                ],
            )
        ],
    )


def create_a2a_app(
    settings: Settings | None = None,
    llm: Any | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    base_url = cfg.a2a_specialist_url.rstrip("/")
    card = build_agent_card(base_url)

    handler = DefaultRequestHandler(
        agent_executor=PolicySpecialistA2AExecutor(llm=llm),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )

    app = FastAPI(
        title="Campus Policy Specialist A2A Server",
        version="1.0.0",
    )

    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(
            request_handler=handler,
            rpc_url="/",
            enable_v0_3_compat=True,
        ),
    )

    @app.get("/.well-known/agent.json", tags=["A2A: Agent Card"])
    async def legacy_agent_card() -> JSONResponse:
        return JSONResponse(content=agent_card_to_dict(card))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "a2a-policy-specialist",
            "agent_name": card.name,
            "url": base_url,
        }

    return app


app = create_a2a_app()


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run(
        "src.a2a_specialist.server:app",
        host=cfg.a2a_specialist_host,
        port=cfg.a2a_specialist_port,
        reload=False,
    )
