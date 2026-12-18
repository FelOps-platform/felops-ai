"""Backend REST connector, catalog, and webhook adapters (§4.3, §5.1, §7, §9)."""

from felops.adapters.connector.backend import BackendConnector, BackendConnectorConfig
from felops.adapters.connector.catalog import BackendCatalogClient
from felops.adapters.connector.webhook import BackendWebhookSender

__all__ = [
    "BackendCatalogClient",
    "BackendConnector",
    "BackendConnectorConfig",
    "BackendWebhookSender",
]
