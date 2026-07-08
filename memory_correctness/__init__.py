"""memory-correctness: Post-retrieval correctness layer for AI agent memory."""

__version__ = "0.1.0"

__all__ = [
    "Memory",
    "CompileResult",
    "CompilerConfig",
    "GateResult",
    "MemoryCorrectnessCompiler",
    "GeminiExtractor",
    "LLMExtractor",
    "MetadataRepairAdapter",
    "NoOpExtractor",
    "OpenAICompatibleHTTPExtractor",
    "OpenAIExtractor",
    "ScoringWeights",
    "TaskFrame",
    "extract_correctness_metadata",
]


def __getattr__(name):
    if name == "MemoryCorrectnessCompiler":
        from memory_correctness.compiler import MemoryCorrectnessCompiler

        return MemoryCorrectnessCompiler

    if name in {
        "GeminiExtractor",
        "LLMExtractor",
        "MetadataRepairAdapter",
        "NoOpExtractor",
        "OpenAICompatibleHTTPExtractor",
        "OpenAIExtractor",
        "extract_correctness_metadata",
    }:
        from memory_correctness import extraction

        return getattr(extraction, name)

    if name in {
        "Memory",
        "CompileResult",
        "CompilerConfig",
        "GateResult",
        "ScoringWeights",
        "TaskFrame",
    }:
        from memory_correctness import models

        return getattr(models, name)

    raise AttributeError(name)
