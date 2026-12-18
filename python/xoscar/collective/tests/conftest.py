# Copyright 2026 XProbe Inc.
# Licensed under the Apache License, Version 2.0.
"""Local pytest configuration for the collective test-suite.

Overrides the ``unused_tcp_port`` fixture with a small, dependency-free
implementation from ``_helpers`` (dynamic ports instead of the historical fixed
``25001``).
"""

from ._helpers import unused_tcp_port, unused_tcp_port_factory

__all__ = ["unused_tcp_port", "unused_tcp_port_factory"]
