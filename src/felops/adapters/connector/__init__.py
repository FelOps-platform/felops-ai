"""Backend REST connector and catalog adapters (§4.3, §5.1, contract §4.1, §7)."""

from felops.adapters.connector.backend import BackendConnector, BackendConnectorConfig
from felops.adapters.connector.catalog import BackendCatalogClient

__all__ = ["BackendCatalogClient", "BackendConnector", "BackendConnectorConfig"]
