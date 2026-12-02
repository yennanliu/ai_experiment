"""Semantic layer: model loading, schema checking, join paths (tech design §3)."""

from llm_bi.semantic.loader import ModelIssue, SemanticModelError, load_model
from llm_bi.semantic.model import Dimension, Join, JoinPathError, JoinStep, Metric, SemanticModel, Table
from llm_bi.semantic.schema_check import SchemaMismatchError, check_schema, introspect

__all__ = [
    "Dimension", "Join", "JoinPathError", "JoinStep", "Metric", "ModelIssue", "SchemaMismatchError",
    "SemanticModel", "SemanticModelError", "Table", "check_schema", "introspect", "load_model",
]
