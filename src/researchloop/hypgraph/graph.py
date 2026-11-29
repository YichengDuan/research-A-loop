"""The hypothesis graph: an in-memory store with the M4.0 rules, persisted to SQLite per run.

Rules enforced here (not by convention):

1. Anything an LLM adds is `proposed`, with no confidence and `causal=False`.
2. Only `runtime` or `human` actors change a claim's status, and every change is audited.
3. `supported` / `refuted` need at least one promoting `EvidenceRecord` (controlled, factorial,
   paired or single measurement, with experiment ids, isolated intervention). Predictions and
   observational evidence never promote.
4. A promoted claim takes the evidence's scope. A claim already pinned to a scope can only be
   promoted by evidence from inside that scope.
5. `causal=True` only from a local controlled design (controlled or factorial, isolated, no
   declared confounders), and only together with a promotion.
6. A human may override a status (recorded as such); it never fabricates evidence.
"""

from __future__ import annotations

import json
import time
from typing import Any, Iterable

from researchloop.hypgraph.schema import (
    SCHEMA_VERSION,
    STRUCTURAL,
    AuditEntry,
    EvidenceRecord,
    GraphEdge,
    GraphNode,
    NodeKind,
    Relation,
    Scope,
    Source,
    Status,
    VersionNode,
    stable_id,
)


class GraphRuleError(ValueError):
    """An operation the graph's evidence rules forbid."""


class HypothesisGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.edges: dict[str, GraphEdge] = {}
        self.evidence: dict[str, EvidenceRecord] = {}
        self.versions: dict[str, VersionNode] = {}
        self.audit: list[AuditEntry] = []
        self.ops = 0  # maintenance operations (graph maintenance cost metric)
        self._dirty: set[tuple[str, str]] = set()

    # ------------------------------------------------------------------ add
    def add_node(self, node: GraphNode) -> GraphNode:
        self.ops += 1
        if node.source == Source.LLM:
            node = node.model_copy(update={"status": Status.PROPOSED, "confidence": None, "evidence_ids": []})
        old = self.nodes.get(node.node_id)
        if old is not None:
            # merging never changes status or evidence: that goes through set_status
            merged = old.model_copy(update={"attrs": {**old.attrs, **node.attrs},
                                            "label": old.label or node.label})
            self.nodes[node.node_id] = merged
            self._dirty.add(("node", node.node_id))
            return merged
        self.nodes[node.node_id] = node
        self._dirty.add(("node", node.node_id))
        return node

    def node(self, kind: NodeKind, label: str, *, scope: Scope | None = None, source: Source = Source.RUNTIME,
             node_id: str | None = None, **attrs: Any) -> GraphNode:
        nid = node_id or stable_id(kind.value[:3], kind.value, label)
        return self.add_node(GraphNode(node_id=nid, kind=kind, label=label, scope=scope or Scope(), source=source,
                                       attrs=attrs))

    def add_edge(self, src: str, rel: Relation, dst: str, *, scope: Scope | None = None,
                 source: Source = Source.RUNTIME, attrs: dict[str, Any] | None = None,
                 edge_id: str | None = None) -> GraphEdge:
        self.ops += 1
        for end in (src, dst):
            if end not in self.nodes:
                raise GraphRuleError(f"edge endpoint '{end}' is not a node")
        scope = scope or Scope()
        eid = edge_id or stable_id("e", src, rel.value, dst, scope.key())
        old = self.edges.get(eid)
        if old is not None:
            if attrs:
                old = old.model_copy(update={"attrs": {**old.attrs, **attrs}})
                self.edges[eid] = old
                self._dirty.add(("edge", eid))
            return old
        status = Status.SUPPORTED if (rel in STRUCTURAL and source == Source.RUNTIME
                                      and rel not in (Relation.EXPLAINS, Relation.TARGETS)) else Status.PROPOSED
        e = GraphEdge(edge_id=eid, src=src, rel=rel, dst=dst, scope=scope, status=status, source=source,
                      attrs=attrs or {})
        self.edges[eid] = e
        self._dirty.add(("edge", eid))
        return e

    def add_evidence(self, ev: EvidenceRecord) -> EvidenceRecord:
        self.ops += 1
        if ev.created_at is None:
            ev = ev.model_copy(update={"created_at": time.time()})
        self.evidence[ev.evidence_id] = ev
        self._dirty.add(("evidence", ev.evidence_id))
        return ev

    def add_version(self, v: VersionNode) -> VersionNode:
        self.ops += 1
        old = self.versions.get(v.commit)
        if old is not None:
            v = old.model_copy(update={k: val for k, val in v.model_dump().items()
                                       if val not in (None, [], {}) and k != "commit"})
        self.versions[v.commit] = v
        self._dirty.add(("version", v.commit))
        return v

    # ------------------------------------------------------------------ status changes
    def set_status(self, target: str, new: Status, *, actor: Source, evidence: Iterable[EvidenceRecord] = (),
                   reason: str = "", causal: bool = False, confidence: float | None = None) -> None:
        """The only way a claim changes status. Raises GraphRuleError when the evidence rules forbid it."""
        self.ops += 1
        evs = list(evidence)
        obj: GraphNode | GraphEdge
        if target in self.nodes:
            obj, ttype = self.nodes[target], "node"
        elif target in self.edges:
            obj, ttype = self.edges[target], "edge"
        else:
            raise GraphRuleError(f"unknown claim '{target}'")
        if actor == Source.LLM:
            raise GraphRuleError("an LLM may propose claims but never change their status")
        if actor == Source.MODEL:
            raise GraphRuleError("a model prediction is not evidence and never changes a claim's status")
        for ev in evs:
            if ev.evidence_id not in self.evidence:
                self.add_evidence(ev)
        new_scope = obj.scope
        if new in (Status.SUPPORTED, Status.REFUTED) and actor != Source.HUMAN:
            ok = []
            why = []
            for ev in evs:
                can, w = ev.can_promote()
                if can and not obj.scope.covers(ev.scope):
                    can, w = False, "evidence scope differs from the claim's scope: " + ", ".join(
                        obj.scope.mismatch(ev.scope))
                (ok if can else why).append(ev if can else w)
            if not ok:
                raise GraphRuleError(f"cannot mark '{target}' {new.value}: " + ("; ".join(map(str, why))
                                                                                or "no evidence"))
            if causal and not all(e.causal_design() for e in ok):
                raise GraphRuleError("a causal claim needs a local controlled design (controlled/factorial, "
                                     "isolated, no declared confounders)")
            # a claim holds where it was tested: adopt the (common) evidence scope
            scopes = {e.scope.key() for e in ok}
            if len(scopes) != 1:
                raise GraphRuleError("evidence from different scopes cannot be pooled into one claim")
            new_scope = ok[0].scope
        elif causal:
            raise GraphRuleError("causal=True only together with a promotion to supported/refuted")
        old_status = obj.status
        upd: dict[str, Any] = {"status": new, "scope": new_scope,
                               "evidence_ids": sorted(set(obj.evidence_ids) | {e.evidence_id for e in evs})}
        if confidence is not None:
            upd["confidence"] = confidence
        if ttype == "edge":
            upd["causal"] = bool(causal and new in (Status.SUPPORTED, Status.REFUTED))
            self.edges[target] = obj.model_copy(update=upd)  # type: ignore[union-attr]
        else:
            self.nodes[target] = obj.model_copy(update=upd)  # type: ignore[union-attr]
        self._dirty.add((ttype, target))
        self.audit.append(AuditEntry(target=target, target_type=ttype, old=old_status, new=new, actor=actor,
                                     evidence_ids=[e.evidence_id for e in evs], reason=reason, ts=time.time()))
        self._dirty.add(("audit", str(len(self.audit) - 1)))

    def set_confidence(self, target: str, p: float) -> None:
        """Posterior bookkeeping (no status change, not audited as a promotion)."""
        if target in self.nodes:
            self.nodes[target] = self.nodes[target].model_copy(update={"confidence": p})
            self._dirty.add(("node", target))

    # ------------------------------------------------------------------ queries
    def of_kind(self, kind: NodeKind) -> list[GraphNode]:
        return [n for n in self.nodes.values() if n.kind == kind]

    def out(self, src: str, rel: Relation | None = None) -> list[GraphEdge]:
        return [e for e in self.edges.values() if e.src == src and (rel is None or e.rel == rel)]

    def into(self, dst: str, rel: Relation | None = None) -> list[GraphEdge]:
        return [e for e in self.edges.values() if e.dst == dst and (rel is None or e.rel == rel)]

    def between(self, a: str, b: str, rel: Relation) -> list[GraphEdge]:
        return [e for e in self.edges.values() if e.rel == rel and {e.src, e.dst} == {a, b}]

    def facts(self, scope: Scope | None = None) -> list[dict[str, Any]]:
        """Claims that may be reported as findings: supported/refuted, with their evidence trail.
        With `scope`, only claims whose scope covers it."""
        out = []
        for obj in [*self.nodes.values(), *self.edges.values()]:
            if obj.status not in (Status.SUPPORTED, Status.REFUTED):
                continue
            if isinstance(obj, GraphEdge) and obj.rel in STRUCTURAL and obj.rel not in (
                    Relation.EXPLAINS, Relation.TARGETS):
                continue
            if scope is not None and not obj.scope.covers(scope):
                continue
            out.append(self.trace(obj.node_id if isinstance(obj, GraphNode) else obj.edge_id))
        return out

    def trace(self, target: str) -> dict[str, Any]:
        """A claim with the evidence and experiment ids behind it (acceptance: every conclusion traceable)."""
        obj = self.nodes.get(target) or self.edges.get(target)
        if obj is None:
            raise KeyError(target)
        evs = [self.evidence[e] for e in obj.evidence_ids if e in self.evidence]
        d: dict[str, Any] = {"id": target, "status": obj.status.value, "scope": obj.scope.model_dump(),
                             "confidence": obj.confidence,
                             "evidence": [{"evidence_id": e.evidence_id, "kind": e.kind.value,
                                           "experiment_ids": e.experiment_ids, "result": e.result} for e in evs],
                             "audit": [a.model_dump(mode="json") for a in self.audit if a.target == target]}
        if isinstance(obj, GraphNode):
            d.update(type="node", kind=obj.kind.value, label=obj.label)
        else:
            d.update(type="edge", rel=obj.rel.value, src=self.nodes[obj.src].label, dst=self.nodes[obj.dst].label,
                     causal=obj.causal)
        return d

    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for n in self.nodes.values():
            by_kind[n.kind.value] = by_kind.get(n.kind.value, 0) + 1
        by_status: dict[str, int] = {}
        for e in self.edges.values():
            if e.rel in STRUCTURAL and e.rel not in (Relation.EXPLAINS, Relation.TARGETS):
                continue
            by_status[e.status.value] = by_status.get(e.status.value, 0) + 1
        return {"schema_version": SCHEMA_VERSION, "nodes": by_kind, "claims_by_status": by_status,
                "evidence": len(self.evidence), "versions": len(self.versions), "audit": len(self.audit),
                "ops": self.ops}

    # ------------------------------------------------------------------ (de)serialization
    def to_json(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION,
                "nodes": [n.model_dump(mode="json") for n in self.nodes.values()],
                "edges": [e.model_dump(mode="json") for e in self.edges.values()],
                "evidence": [e.model_dump(mode="json") for e in self.evidence.values()],
                "versions": [v.model_dump(mode="json") for v in self.versions.values()],
                "audit": [a.model_dump(mode="json") for a in self.audit]}

    @classmethod
    def from_json(cls, doc: dict[str, Any]) -> "HypothesisGraph":
        if doc.get("schema_version") != SCHEMA_VERSION:
            raise GraphRuleError(f"unsupported graph schema {doc.get('schema_version')!r} (want {SCHEMA_VERSION})")
        g = cls()
        g.nodes = {n["node_id"]: GraphNode.model_validate(n) for n in doc.get("nodes", [])}
        g.edges = {e["edge_id"]: GraphEdge.model_validate(e) for e in doc.get("edges", [])}
        g.evidence = {e["evidence_id"]: EvidenceRecord.model_validate(e) for e in doc.get("evidence", [])}
        g.versions = {v["commit"]: VersionNode.model_validate(v) for v in doc.get("versions", [])}
        g.audit = [AuditEntry.model_validate(a) for a in doc.get("audit", [])]
        return g


# ---------------------------------------------------------------------- SQLite persistence (per run)
class GraphStore:
    """Persists one run's graph in the runtime database (migration 004). In-run records only: there
    is no cross-run or cross-project retrieval (that is Phase 5)."""

    def __init__(self, store: Any, run_id: str):
        self.store, self.run_id = store, run_id

    def load(self) -> HypothesisGraph:
        g = HypothesisGraph()
        s, r = self.store, self.run_id
        for row in s.all("SELECT body_json FROM hg_nodes WHERE run_id=?", r):
            n = GraphNode.model_validate_json(row["body_json"])
            g.nodes[n.node_id] = n
        for row in s.all("SELECT body_json FROM hg_edges WHERE run_id=?", r):
            e = GraphEdge.model_validate_json(row["body_json"])
            g.edges[e.edge_id] = e
        for row in s.all("SELECT body_json FROM hg_evidence WHERE run_id=?", r):
            ev = EvidenceRecord.model_validate_json(row["body_json"])
            g.evidence[ev.evidence_id] = ev
        for row in s.all("SELECT body_json FROM hg_versions WHERE run_id=?", r):
            v = VersionNode.model_validate_json(row["body_json"])
            g.versions[v.commit] = v
        for row in s.all("SELECT body_json FROM hg_audit WHERE run_id=? ORDER BY seq", r):
            g.audit.append(AuditEntry.model_validate_json(row["body_json"]))
        g._dirty.clear()
        return g

    def save(self, g: HypothesisGraph) -> int:
        """Write what changed since load/last save. Returns the number of rows written."""
        now = time.time()
        n = 0
        s, r = self.store, self.run_id
        with s.tx():
            for kind, key in sorted(g._dirty):
                if kind == "node":
                    o = g.nodes[key]
                    s.execute("INSERT OR REPLACE INTO hg_nodes(run_id, node_id, kind, status, body_json, updated_at)"
                              " VALUES (?,?,?,?,?,?)", r, key, o.kind.value, o.status.value, o.model_dump_json(), now)
                elif kind == "edge":
                    e = g.edges[key]
                    s.execute("INSERT OR REPLACE INTO hg_edges(run_id, edge_id, src, rel, dst, status, causal, "
                              "body_json, updated_at) VALUES (?,?,?,?,?,?,?,?,?)", r, key, e.src, e.rel.value, e.dst,
                              e.status.value, int(e.causal), e.model_dump_json(), now)
                elif kind == "evidence":
                    ev = g.evidence[key]
                    s.execute("INSERT OR REPLACE INTO hg_evidence(run_id, evidence_id, kind, body_json, created_at)"
                              " VALUES (?,?,?,?,?)", r, key, ev.kind.value, ev.model_dump_json(), now)
                elif kind == "version":
                    v = g.versions[key]
                    s.execute("INSERT OR REPLACE INTO hg_versions(run_id, commit_sha, status, body_json, updated_at)"
                              " VALUES (?,?,?,?,?)", r, key, v.status.value, v.model_dump_json(), now)
                elif kind == "audit":
                    a = g.audit[int(key)]
                    s.execute("INSERT OR IGNORE INTO hg_audit(run_id, seq, target, new_status, body_json, created_at)"
                              " VALUES (?,?,?,?,?,?)", r, int(key), a.target, a.new.value, a.model_dump_json(), now)
                n += 1
        g._dirty.clear()
        return n


def dumps_graph(g: HypothesisGraph) -> str:
    return json.dumps(g.to_json(), indent=1, sort_keys=True)
