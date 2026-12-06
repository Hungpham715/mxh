"""Deterministic provider for tests and the clearly labelled local demo.

Package split of the former fake.py module (project 300-line-per-file limit):
the provider is assembled from the mixins in the child modules and re-exported
here, so `from graphrag.llm.fake import FakeLLMProvider` keeps working.
"""

from graphrag.llm.fake.provider import FakeLLMProvider

__all__ = ["FakeLLMProvider"]
