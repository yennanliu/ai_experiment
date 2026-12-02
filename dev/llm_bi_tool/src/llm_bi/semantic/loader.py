"""Load semantic model YAML into a SemanticModel (tech design §3.3, §3.7).

All problems are collected and raised together as SemanticModelError, each
with a code, the file, and the item it concerns.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import sqlglot
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError
from sqlglot import exp

from llm_bi.semantic.model import (
    Dimension,
    Join,
    Metric,
    SemanticModel,
    Table,
    count_shortest_safe_paths,
)

CARDINALITIES = ("many_to_one", "one_to_one", "one_to_many")
SECTIONS = ("tables", "derived_tables", "dimensions", "metrics")


# --- errors --------------------------------------------------------------


@dataclass(frozen=True)
class ModelIssue:
    code: str
    message: str
    file: str = ""
    where: str = ""

    def __str__(self) -> str:
        location = ": ".join(part for part in (self.file, self.where) if part)
        return f"[{self.code}] {location}: {self.message}" if location else f"[{self.code}] {self.message}"


class SemanticModelError(Exception):
    def __init__(self, issues: list[ModelIssue]):
        self.issues = issues
        super().__init__("semantic model is invalid:\n" + "\n".join(f"  {i}" for i in issues))

    @property
    def codes(self) -> set[str]:
        return {i.code for i in self.issues}


# --- raw YAML shapes -----------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RawJoin(_Strict):
    on: str
    type: str


class RawTable(_Strict):
    description: str = ""
    primary_key: str | list[str]
    time_column: str | None = None
    joins: dict[str, RawJoin] = {}


class RawDerivedTable(RawTable):
    sql: str
    columns: list[str] | None = None


class RawDimension(_Strict):
    sql: str
    table: str
    type: Literal["string", "number", "date"] | None = None
    description: str = ""
    label: str | None = None
    sample_values: bool = False
    aliases: list[str] = []


class RawMetric(_Strict):
    description: str = ""
    label: str | None = None
    type: Literal["simple", "ratio"] = "simple"
    table: str | None = None
    sql: str | None = None
    filters: list[str] = []
    additive: bool | None = None
    format: Literal["currency", "percent", "number", "integer"] | None = None
    numerator: str | None = None
    denominator: str | None = None
    aliases: list[str] = []


RAW = {"tables": RawTable, "derived_tables": RawDerivedTable, "dimensions": RawDimension, "metrics": RawMetric}


# --- YAML reading --------------------------------------------------------


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys and reads YAML 1.2 booleans.

    YAML 1.1 turns on/off/yes/no into booleans, which would make every join's
    `on:` key the boolean True. Only true/false are booleans here.
    """


_UniqueKeyLoader.yaml_implicit_resolvers = {
    first: [(tag, regex) for tag, regex in resolvers if tag != "tag:yaml.org,2002:bool"]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_UniqueKeyLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)


def _construct_mapping(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def parse_yaml(text: str):
    """Parse model YAML the way the loader does (YAML 1.2 booleans, no duplicate keys)."""
    return yaml.load(text, Loader=_UniqueKeyLoader)


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted([*path.glob("*.yaml"), *path.glob("*.yml")])
    return [path]


def _read(path: Path, issues: list[ModelIssue]) -> dict | None:
    try:
        data = parse_yaml(path.read_text(encoding="utf-8"))
    except yaml.constructor.ConstructorError as exc:
        issues.append(ModelIssue("duplicate_key", str(exc.problem), path.name, f"line {exc.problem_mark.line + 1}"))
        return None
    except yaml.YAMLError as exc:
        issues.append(ModelIssue("invalid_yaml", str(exc).splitlines()[0], path.name))
        return None
    if data is None:
        return {}
    if not isinstance(data, dict):
        issues.append(ModelIssue("invalid_model", "top level must be a mapping", path.name))
        return None
    return data


def model_hash(merged: dict) -> str:
    canonical = json.dumps(merged, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --- SQL helpers ---------------------------------------------------------


def _columns(sql: str, issues: list[ModelIssue], file: str, where: str, *, condition: bool = False):
    """Qualified (table, column) references in a SQL snippet, or None if it can't be parsed."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite", into=exp.Condition if condition else None)
    except sqlglot.errors.ParseError as exc:
        issues.append(ModelIssue("invalid_sql", f"cannot parse {sql!r}: {str(exc).splitlines()[0]}", file, where))
        return None
    refs = set()
    for column in tree.find_all(exp.Column):
        if not column.table:
            issues.append(
                ModelIssue("unqualified_column", f"column {column.name!r} must be written as table.column", file, where)
            )
            continue
        refs.add((column.table, column.name))
    return frozenset(refs)


# --- loading -------------------------------------------------------------


def load_model(path: str | Path) -> SemanticModel:
    path = Path(path)
    issues: list[ModelIssue] = []
    files = _files(path)
    if not files:
        raise SemanticModelError([ModelIssue("no_model_files", f"no .yaml files in {path}", str(path))])

    merged: dict = {}
    origin: dict[tuple[str, str], str] = {}
    for file in files:
        data = _read(file, issues)
        if data is None:
            continue
        for key, value in data.items():
            if key == "version":
                if merged.get("version") not in (None, value):
                    issues.append(ModelIssue("invalid_model", "files disagree on version", file.name, "version"))
                merged["version"] = value
                continue
            if key not in SECTIONS:
                issues.append(ModelIssue("invalid_model", f"unknown top-level key {key!r}", file.name, key))
                continue
            if not isinstance(value, dict):
                issues.append(ModelIssue("invalid_model", f"{key} must be a mapping", file.name, key))
                continue
            section = merged.setdefault(key, {})
            for name, body in value.items():
                if name in section:
                    issues.append(
                        ModelIssue("duplicate_name", f"{key[:-1]} {name!r} is also defined in {origin[(key, name)]}", file.name, name)
                    )
                    continue
                section[name] = body
                origin[(key, name)] = file.name

    if issues:
        raise SemanticModelError(issues)

    raw: dict[str, dict] = {s: {} for s in SECTIONS}
    for section, cls in RAW.items():
        for name, body in merged.get(section, {}).items():
            file = origin[(section, name)]
            if section in ("tables", "derived_tables"):
                for target, join in ((body or {}).get("joins") or {}).items():
                    if isinstance(join, dict) and join.get("type") not in CARDINALITIES:
                        issues.append(
                            ModelIssue(
                                "invalid_cardinality",
                                f"join to {target} has type {join.get('type')!r}; use one of {', '.join(CARDINALITIES)}",
                                file,
                                f"{name}.joins.{target}",
                            )
                        )
            try:
                raw[section][name] = cls.model_validate(body or {})
            except ValidationError as exc:
                for err in exc.errors():
                    loc = ".".join(str(p) for p in err["loc"])
                    issues.append(ModelIssue("invalid_model", err["msg"], file, f"{name}.{loc}" if loc else name))
    if issues:
        raise SemanticModelError(issues)

    model = _build(raw, origin, merged, issues)
    if issues:
        raise SemanticModelError(issues)
    return model


def _build(raw: dict[str, dict], origin: dict, merged: dict, issues: list[ModelIssue]) -> SemanticModel:
    def file_of(section: str, name: str) -> str:
        return origin.get((section, name), "")

    # names: tables and derived tables share a namespace; metrics and dimensions share another
    for name in raw["tables"].keys() & raw["derived_tables"].keys():
        issues.append(ModelIssue("duplicate_name", f"{name!r} is both a table and a derived table", file_of("derived_tables", name), name))
    for name in raw["metrics"].keys() & raw["dimensions"].keys():
        issues.append(ModelIssue("duplicate_name", f"{name!r} is both a metric and a dimension", file_of("dimensions", name), name))

    table_names = raw["tables"].keys() | raw["derived_tables"].keys()
    names = raw["metrics"].keys() | raw["dimensions"].keys()
    seen_aliases: dict[str, str] = {}
    for section in ("metrics", "dimensions"):
        for name, item in raw[section].items():
            for alias in item.aliases:
                if alias in names or alias in seen_aliases:
                    clash = alias if alias in names else seen_aliases[alias]
                    issues.append(ModelIssue("alias_conflict", f"alias {alias!r} clashes with {clash!r}", file_of(section, name), name))
                seen_aliases.setdefault(alias, name)

    def check_tables(refs, file, where):
        for table, _ in refs or ():
            if table not in table_names:
                issues.append(ModelIssue("unknown_table_ref", f"refers to undeclared table {table!r}", file, where))

    # tables
    tables: dict[str, Table] = {}
    for section in ("tables", "derived_tables"):
        for name, rt in raw[section].items():
            file = file_of(section, name)
            joins = {}
            for target, rj in rt.joins.items():
                where = f"{name}.joins.{target}"
                if target not in table_names:
                    issues.append(ModelIssue("unknown_join_target", f"joins to undeclared table {target!r}", file, where))
                    continue
                refs = _columns(rj.on, issues, file, where, condition=True)
                for table, _ in refs or ():
                    if table not in (name, target):
                        issues.append(ModelIssue("unknown_table_ref", f"join condition may only use {name} and {target}", file, where))
                joins[target] = Join(name, target, rj.on, rj.type, refs or frozenset())
            pk = [rt.primary_key] if isinstance(rt.primary_key, str) else list(rt.primary_key)
            tables[name] = Table(
                name=name,
                primary_key=pk,
                time_column=rt.time_column,
                joins=joins,
                derived=section == "derived_tables",
                sql=getattr(rt, "sql", None),
                columns=getattr(rt, "columns", None),
                description=rt.description,
            )

    # dimensions
    dimensions: dict[str, Dimension] = {}
    for name, rd in raw["dimensions"].items():
        file = file_of("dimensions", name)
        if rd.table not in table_names:
            issues.append(ModelIssue("unknown_table", f"dimension {name!r} uses undeclared table {rd.table!r}", file, name))
        refs = _columns(rd.sql, issues, file, name)
        check_tables(refs, file, name)
        dimensions[name] = Dimension(
            name=name, sql=rd.sql.strip(), table=rd.table, type=rd.type, description=rd.description, label=rd.label,
            sample_values=rd.sample_values, aliases=list(rd.aliases), columns_used=refs or frozenset(),
        )

    # simple metrics first, then ratios that refer to them
    metrics: dict[str, Metric] = {}
    for name, rm in raw["metrics"].items():
        if rm.type != "simple":
            continue
        file = file_of("metrics", name)
        if not rm.table or not rm.sql:
            issues.append(ModelIssue("invalid_model", "a simple metric needs table and sql", file, name))
            continue
        if rm.table not in table_names:
            issues.append(ModelIssue("unknown_table", f"metric {name!r} uses undeclared table {rm.table!r}", file, name))
        refs = set(_columns(rm.sql, issues, file, name) or ())
        for i, condition in enumerate(rm.filters):
            refs |= _columns(condition, issues, file, f"{name}.filters[{i}]", condition=True) or set()
        check_tables(refs, file, name)
        metrics[name] = Metric(
            name=name, kind="simple", table=rm.table, sql=rm.sql.strip(), filters=list(rm.filters),
            additive=bool(rm.additive), format=rm.format, description=rm.description, label=rm.label,
            aliases=list(rm.aliases), columns_used=frozenset(refs),
        )
    for name, rm in raw["metrics"].items():
        if rm.type != "ratio":
            continue
        file = file_of("metrics", name)
        parts = []
        for role in ("numerator", "denominator"):
            ref = getattr(rm, role)
            if not ref or ref not in metrics:
                issues.append(ModelIssue("unknown_metric_ref", f"{role} {ref!r} is not a simple metric", file, name))
            else:
                parts.append(metrics[ref])
        if len(parts) != 2:
            continue
        if parts[0].table != parts[1].table:
            issues.append(
                ModelIssue("ratio_tables_differ", f"numerator uses {parts[0].table} but denominator uses {parts[1].table}", file, name)
            )
            continue
        metrics[name] = Metric(
            name=name, kind="ratio", table=parts[0].table, numerator=parts[0].name, denominator=parts[1].name,
            additive=False, format=rm.format, description=rm.description, label=rm.label, aliases=list(rm.aliases),
            columns_used=parts[0].columns_used | parts[1].columns_used,
        )

    model = SemanticModel(
        version=merged.get("version"), hash=model_hash(merged),
        tables=tables, dimensions=dimensions, metrics=metrics,
    )

    if not issues:
        graph = model.edges()
        for a in tables:
            for b in tables:
                if a != b and count_shortest_safe_paths(graph, a, b) > 1:
                    issues.append(
                        ModelIssue("ambiguous_join_path", f"more than one shortest join path from {a} to {b}", "", f"{a}->{b}")
                    )
    return model
