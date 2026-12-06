"""Small evidence-consistent synthetic graph implementing every query action.

Facade module: re-exports the names other files import from
`graphrag.graph.fake_graph` so the package split stays invisible to callers.
"""

from graphrag.graph.fake_graph.fixtures import FAKE_AUTHOR_COMMUNITIES
from graphrag.graph.fake_graph.repository import FakeGraphRepository

__all__ = ["FAKE_AUTHOR_COMMUNITIES", "FakeGraphRepository"]
