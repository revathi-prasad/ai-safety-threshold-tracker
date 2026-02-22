"""
Chain Assembly Module - Build JustificationChains from data sources.

This module assembles the bidirectional traceability chains that connect:
Policy → Requirement → Gap → Mapping → Threshold → Live Data → Status
"""

from .chain_builder import ChainBuilder, ChainAssemblyError

__all__ = ['ChainBuilder', 'ChainAssemblyError']
