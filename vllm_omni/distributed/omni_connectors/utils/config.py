# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass, field
from typing import Any

from .logging import get_connector_logger

logger = get_connector_logger(__name__)

TRANSFER_ENGINE_CONNECTOR_NAMES = frozenset(
    {
        "MooncakeTransferEngineConnector",
        "MoriTransferEngineConnector",
        "YuanrongTransferEngineConnector",
        "NixlConnector",
    }
)

# Connector `extra` keys that are unique per launch (see `load_omni_transfer_config`),
# or carry stage routing identity without affecting the model computation graph.
PER_LAUNCH_EXTRA_KEYS = frozenset({"wakeup_scope"})
NON_COMPILE_CONNECTOR_KEYS = PER_LAUNCH_EXTRA_KEYS | frozenset({"stage_id", "from_stage", "to_stage"})
NON_COMPILE_OMNI_KV_KEYS = frozenset(
    {
        "stage_id",
        "omni_from_stage",
        "omni_to_stage",
        "engine_input_source",
    }
)


def connector_hash_factors(connector_config: dict[str, Any]) -> dict[str, Any]:
    """Filters the entries of a serialized connector dict to get the config to be used for the
    compile cache key (excluding per-launch UUIDs and stage routing IDs)."""
    factors: dict[str, Any] = {}
    for key, value in connector_config.items():
        if key in NON_COMPILE_CONNECTOR_KEYS:
            continue
        factors[key] = connector_hash_factors(value) if isinstance(value, dict) else value
    return factors


def omni_kv_hash_factors(omni_kv_config: dict[str, Any]) -> dict[str, Any]:
    """Filters `omni_kv_config` for the compile cache key, keeping graph-shaping flags
    (e.g. `need_send_cache`, `need_recv_cache`, `per_sample_kv`) while stripping per-launch
    connector UUIDs and stage routing IDs."""
    factors = {key: value for key, value in omni_kv_config.items() if key not in NON_COMPILE_OMNI_KV_KEYS}
    if isinstance(factors.get("connector_config"), dict):
        factors["connector_config"] = connector_hash_factors(factors["connector_config"])
    return factors


def get_stage_connector_role(model_config: Any) -> str | None:
    """Return the configured stage connector direction, if explicit."""
    connector_config = getattr(model_config, "stage_connector_config", None)
    if isinstance(connector_config, dict):
        extra = connector_config.get("extra")
    else:
        extra = getattr(connector_config, "extra", None)
    if isinstance(extra, dict):
        role = extra.get("role")
        return role if isinstance(role, str) else None
    return None


def stage_receives_chunks(model_config: Any) -> bool:
    """Whether connector chunks, rather than the orchestrator, feed a stage."""
    return bool(getattr(model_config, "async_chunk", True)) and get_stage_connector_role(model_config) not in {
        "sender",
        "none",
    }


def stage_sends_async_output(model_config: Any) -> bool:
    """Whether async output should be partitioned for connector transport."""
    role = get_stage_connector_role(model_config)
    if role is not None:
        return role == "sender"
    # Preserve legacy partitioning while keeping stage-0 orchestrator bridges
    # on the normal RequestOutput path.
    return getattr(model_config, "stage_id", None) != 0


@dataclass
class ConnectorSpec:
    """Specification for a connector instance."""

    name: str  # e.g., "MooncakeStoreConnector", "SharedMemoryConnector", "YuanrongConnector"
    extra: dict[str, Any] = field(default_factory=dict)  # backend-specific config


@dataclass
class OmniTransferConfig:
    """
    Top-level configuration for OmniConnector system.
    Members:
        connectors: A dictionary of connectors, keyed by (from_stage, to_stage).
        default_connector: The default connector to use if no connector is specified for an edge.
    """

    # Direct mapping: (from_stage, to_stage) -> connector
    connectors: dict[tuple[str, str], ConnectorSpec] = field(default_factory=dict)
    default_connector: ConnectorSpec | None = None

    def get_connector_for_edge(self, from_stage: str, to_stage: str) -> ConnectorSpec | None:
        """Get connector spec for a specific edge."""
        edge_key = (from_stage, to_stage)
        return self.connectors.get(edge_key, self.default_connector)

    def has_connector_for_edge(self, from_stage: str, to_stage: str) -> bool:
        """Check if there's a connector configured for the edge."""
        return self.get_connector_for_edge(from_stage, to_stage) is not None
