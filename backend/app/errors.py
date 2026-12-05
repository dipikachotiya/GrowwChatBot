"""Domain errors shared by the build pipeline and the API."""

from __future__ import annotations


class GrowwChatbotError(Exception):
    """Base class for expected, user-safe application errors."""


class ConfigurationError(GrowwChatbotError):
    """Configuration or corpus file is invalid."""


class AllowlistError(ConfigurationError):
    """A URL or corpus entry violates the five-page allowlist."""


class FetchError(GrowwChatbotError):
    """A page could not be fetched or the response was unusable."""


class ExtractionError(GrowwChatbotError):
    """A page could not be parsed into the required sections."""


class ChunkingError(GrowwChatbotError):
    """Page sections could not be split into safe, deterministic chunks."""


class EmbeddingError(GrowwChatbotError):
    """Text could not be embedded with the configured model."""


class IndexingError(GrowwChatbotError):
    """Embedding or vector-store indexing failed."""


class RetrievalError(GrowwChatbotError):
    """Retrieval could not be completed."""


class GenerationError(GrowwChatbotError):
    """The LLM call failed after retries and fallback."""


class AnswerValidationError(GrowwChatbotError):
    """A generated answer failed a deterministic guardrail."""
