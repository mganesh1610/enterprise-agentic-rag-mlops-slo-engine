"""
LangGraph-compatible multi-agent StateGraph engine with deterministic offline fallback.

When `langgraph` is installed, graphs can export or run through native LangGraph
semantics; when running in offline CI without external LLM/LangGraph dependencies,
`StateGraph` executes the identical directed state-transition DAG with per-node
latency tracing.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, TypedDict

try:
    from langgraph.graph import END as _LG_END  # type: ignore
    from langgraph.graph import StateGraph as _LG_StateGraph  # type: ignore

    HAS_LANGGRAPH = True
except Exception:
    HAS_LANGGRAPH = False
    _LG_END = "__end__"
    _LG_StateGraph = None

END = _LG_END


class PropertyAnalystState(TypedDict, total=False):
    """Shared typed state passed across the 4-node Property Analyst workflow."""

    update_id: str
    email_subject: str
    email_body: str
    broker_name: str
    received_at: str

    # Node 1: intake_extraction
    governance_status: str
    blocked_reason: Optional[str]
    extracted_fields: Dict[str, Any]
    extraction_completeness: float

    # Node 2: address_normalization_matching
    normalized_address: str
    match_method: str
    match_confidence: float
    matched_bbl: Optional[str]
    matched_property: Optional[Dict[str, Any]]

    # Node 3: discrepancy_underwriting_reconciliation
    discrepancy_flags: List[str]
    field_diffs: Dict[str, Dict[str, Any]]
    underwriting_metrics: Dict[str, Any]
    reconciliation_status: str

    # Node 4: report_deck_summary
    reconciliation_id: str
    executive_summary_card: Dict[str, Any]
    execution_trace: List[Dict[str, Any]]


NodeFn = Callable[[PropertyAnalystState], Dict[str, Any]]
RouterFn = Callable[[PropertyAnalystState], str]


class CompiledStateGraph:
    """Deterministic compiled state graph supporting conditional edges and tracing."""

    def __init__(
        self,
        nodes: Dict[str, NodeFn],
        edges: Dict[str, str],
        conditional_edges: Dict[str, tuple[RouterFn, Dict[str, str]]],
        entry_point: str,
        backend_label: str = "langgraph-compatible-local",
    ) -> None:
        self._nodes = nodes
        self._edges = edges
        self._conditional_edges = conditional_edges
        self._entry_point = entry_point
        self.backend_label = backend_label

    def invoke(self, initial_state: PropertyAnalystState) -> PropertyAnalystState:
        state: PropertyAnalystState = dict(initial_state)
        trace: List[Dict[str, Any]] = list(state.get("execution_trace", []))
        current: Optional[str] = self._entry_point
        visited = 0

        while current is not None and current != END:
            if visited > 32:
                raise RuntimeError("Cycle detected in StateGraph execution")
            if current not in self._nodes:
                raise KeyError(f"Unknown graph node: {current}")

            t0 = time.perf_counter()
            delta = self._nodes[current](state)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            if delta:
                state.update(delta)
            trace.append({"node": current, "latency_ms": elapsed_ms})
            visited += 1

            if current in self._conditional_edges:
                router_fn, route_map = self._conditional_edges[current]
                route_key = router_fn(state)
                current = route_map.get(route_key, END)
            else:
                current = self._edges.get(current, END)

        state["execution_trace"] = trace
        return state


class StateGraph:
    """LangGraph-compatible StateGraph builder."""

    def __init__(self, state_schema: Any) -> None:
        self.state_schema = state_schema
        self._nodes: Dict[str, NodeFn] = {}
        self._edges: Dict[str, str] = {}
        self._conditional_edges: Dict[str, tuple[RouterFn, Dict[str, str]]] = {}
        self._entry_point: Optional[str] = None

    def add_node(self, name: str, fn: NodeFn) -> "StateGraph":
        self._nodes[name] = fn
        return self

    def set_entry_point(self, name: str) -> "StateGraph":
        self._entry_point = name
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph":
        self._edges[src] = dst
        return self

    def add_conditional_edges(
        self, src: str, router_fn: RouterFn, route_map: Dict[str, str]
    ) -> "StateGraph":
        self._conditional_edges[src] = (router_fn, route_map)
        return self

    def compile(self) -> Any:
        if not self._entry_point or self._entry_point not in self._nodes:
            raise ValueError("StateGraph requires a valid entry point")

        if HAS_LANGGRAPH and _LG_StateGraph is not None:
            try:
                lg = _LG_StateGraph(self.state_schema)
                for name, fn in self._nodes.items():
                    lg.add_node(name, fn)
                lg.set_entry_point(self._entry_point)
                for src, dst in self._edges.items():
                    lg.add_edge(src, dst)
                for src, (router_fn, route_map) in self._conditional_edges.items():
                    lg.add_conditional_edges(src, router_fn, route_map)
                return lg.compile()
            except Exception:
                pass

        return CompiledStateGraph(
            nodes=dict(self._nodes),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
            entry_point=self._entry_point,
            backend_label="langgraph-compatible-local",
        )
