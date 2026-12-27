"""Public exports for the Grounding-Desk Neuro-Symbolic DU Semantic Compiler."""

from grounding_desk.compiler.ast_equivalence import (
    ASTEquivalenceScore,
    canonicalize_compilation,
    evaluate_ast_equivalence,
)
from grounding_desk.compiler.compact_dsl import (
    CompactDSLBenchmarkReport,
    CompactDSLSyntaxError,
    benchmark_compact_dsl_corpus,
    build_compact_ebnf_grammar,
    build_compact_regex_grammar,
    decode_compact_dsl,
    encode_compact_dsl,
    validate_wire_against_scope,
)
from grounding_desk.compiler.du_compiler import (
    BUTTON_PREFIX,
    BaseDUCompiler,
    DeterministicHybridDUCompiler,
    GeminiDUCompiler,
    VLLMHttpDUCompiler,
)
from grounding_desk.compiler.guideline_matcher import (
    Guideline,
    GuidelineLifecycle,
    GuidelineMatchResult,
    GuidelineMatcher,
    build_default_guidelines,
)
from grounding_desk.compiler.schema_builder import (
    BuiltSchemaBundle,
    ConstrainedSchemaBuilder,
    ValidatedCompilation,
    validate_compiled_commands_and_acl,
)

__all__ = [
    "ASTEquivalenceScore",
    "BUTTON_PREFIX",
    "BaseDUCompiler",
    "BuiltSchemaBundle",
    "CompactDSLBenchmarkReport",
    "CompactDSLSyntaxError",
    "ConstrainedSchemaBuilder",
    "DeterministicHybridDUCompiler",
    "GeminiDUCompiler",
    "Guideline",
    "GuidelineLifecycle",
    "GuidelineMatchResult",
    "GuidelineMatcher",
    "VLLMHttpDUCompiler",
    "ValidatedCompilation",
    "benchmark_compact_dsl_corpus",
    "build_compact_ebnf_grammar",
    "build_compact_regex_grammar",
    "build_default_guidelines",
    "canonicalize_compilation",
    "decode_compact_dsl",
    "encode_compact_dsl",
    "evaluate_ast_equivalence",
    "validate_compiled_commands_and_acl",
    "validate_wire_against_scope",
]
