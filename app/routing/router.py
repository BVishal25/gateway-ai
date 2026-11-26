"""Intelligent router mapping requests to Tier 1 (fast) or Tier 2 (frontier) + fallback chains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.config import GatewaySettings
from app.routing.classifier import ClassificationResult, ComplexityClassifier
from app.schemas import ChatCompletionRequest


@dataclass
class RouteDecision:
    """Routing decision containing tier, ordered model chain, and scoring metadata."""

    tier: Literal["fast", "frontier"]
    model_chain: list[str]
    classification: ClassificationResult
    overridden: bool = False


class IntelligentRouter:
    """Selects Tier 1 (fast) or Tier 2 (frontier) and constructs the fallback chain."""

    def __init__(
        self,
        *,
        settings: GatewaySettings,
        classifier: ComplexityClassifier,
    ) -> None:
        self.settings = settings
        self.classifier = classifier

    async def route(
        self,
        request: ChatCompletionRequest,
        *,
        route_tier_header: str | None = None,
    ) -> RouteDecision:
        """Classify request complexity and resolve target tier and fallback models."""
        requested_tier = (route_tier_header or "auto").strip().lower()
        classification = await self.classifier.classify(request)

        if requested_tier in ("fast", "frontier"):
            tier: Literal["fast", "frontier"] = requested_tier  # type: ignore[assignment]
            return RouteDecision(
                tier=tier,
                model_chain=self.settings.chain_for_tier(tier),
                classification=ClassificationResult(
                    tier=tier,
                    complexity_score=classification.complexity_score,
                    heuristic_score=classification.heuristic_score,
                    semantic_score=classification.semantic_score,
                    signals=[*classification.signals, f"header_override:{tier}"],
                    reason=f"header_override:{tier} ({classification.reason})",
                    prompt_vector=classification.prompt_vector,
                ),
                overridden=True,
            )

        tier = classification.tier
        return RouteDecision(
            tier=tier,
            model_chain=self.settings.chain_for_tier(tier),
            classification=classification,
            overridden=False,
        )
