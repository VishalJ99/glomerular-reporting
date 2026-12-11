"""Ontology closure, supported-lesion cover relations, and DAG inference."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import shortest_path

ROOT = "Glomerular abnormality"


@dataclass(frozen=True)
class LesionDAG:
    # Index spaces: all lesions (schema order) and supported lesions (a subsequence).
    lesions: tuple
    supported: tuple
    columns: np.ndarray
    leaves: np.ndarray
    parents: np.ndarray
    edges: tuple
    topological: tuple
    direct_parents: tuple
    ancestors: dict
    descendants: dict
    expansion: np.ndarray
    distances: np.ndarray

    def upward_max(self, probabilities):
        result = probabilities.copy()
        for child in reversed(self.topological):
            for parent in self.direct_parents[child]:
                result[..., parent] = np.maximum(result[..., parent], result[..., child])
        return result

    def conditional_to_marginal(self, probabilities, fallback=None):
        """Convert conditional heads and clamp unconditional fallback heads."""
        result = probabilities.copy()
        for child in self.topological:
            parents = self.direct_parents[child]
            if parents:
                ceiling = np.min(result[..., list(parents)], axis=-1)
                if fallback is not None and fallback[child]:
                    result[..., child] = np.minimum(result[..., child], ceiling)
                else:
                    result[..., child] *= ceiling
        return result

    def monotone_thresholds(self, thresholds):
        """Ensure each parent's cutoff is at most every child's cutoff."""
        return -self.upward_max(-np.asarray(thresholds))

    def expand(self, calls):
        return np.asarray(calls, dtype=np.uint8) @ self.expansion > 0


def build_dag(schema, presence=None):
    lesions = tuple(schema["keys"][:schema["n_lesions"]])
    if not lesions or len(set(lesions)) != len(lesions) or ROOT in lesions:
        raise ValueError("Expected unique lesion names excluding the virtual root")
    names = (ROOT, *lesions)
    children = {name: set() for name in names}
    parents = {name: set() for name in names}
    for edge in schema["edges"]:
        parent, child = (edge["parent"], edge["child"]) if isinstance(edge, dict) else edge
        if parent not in children or child not in children or child == ROOT:
            raise ValueError("Ontology edge references an invalid lesion or points to the root")
        children[parent].add(child)
        parents[child].add(parent)
    for name in lesions:
        if not parents[name]:
            children[ROOT].add(name)
            parents[name].add(ROOT)

    indegree = {name: len(parents[name]) for name in names}
    order = [ROOT]
    for parent in order:
        for child in sorted(children[parent]):
            indegree[child] -= 1
            if not indegree[child]:
                order.append(child)
    if len(order) != len(names):
        raise ValueError("Ontology contains a cycle")

    ancestors = {name: set() for name in names}
    descendants = {name: set() for name in names}
    for name in order:
        for child in children[name]:
            ancestors[child].update(ancestors[name] | {name})
    for name in reversed(order):
        for child in children[name]:
            descendants[name].update(descendants[child] | {child})

    locked = set(schema["supported_presence"]) & set(lesions)
    if presence is not None:
        observed = {key for key, count in zip(lesions, (presence[:, :len(lesions)] == 1).sum(0)) if count >= 20}
        if observed != locked:
            raise ValueError("Lesion support differs from the locked schema")
    supported = tuple(name for name in lesions if name in locked)
    if not supported:
        raise ValueError("Expected at least one supported lesion")
    index = {name: i for i, name in enumerate(supported)}
    columns = np.array([i for i, name in enumerate(lesions) if name in index])
    # Restrict full-DAG reachability first, then take its transitive reduction.
    # An unsupported intermediate can therefore still link two supported nodes.
    edges = tuple(
        (index[parent], index[child])
        for parent in supported
        for child in supported
        if child in descendants[parent] and not (descendants[parent] & ancestors[child] & locked)
    )
    direct_parents = tuple(tuple(p for p, c in edges if c == j) for j in range(len(supported)))
    leaf_mask = np.array([not (descendants[name] & locked) for name in supported])
    expansion = np.array(
        [[name == ancestor or ancestor in ancestors[name] for ancestor in lesions] for name in supported],
        dtype=np.uint8,
    )
    adjacency = np.array([[child in children[parent] for child in names] for parent in names])
    full_distances = shortest_path(adjacency, directed=False, unweighted=True).astype(int)
    return LesionDAG(
        lesions, supported, columns, np.flatnonzero(leaf_mask), np.flatnonzero(~leaf_mask), edges,
        tuple(index[name] for name in order if name in index), direct_parents,
        {name: frozenset(ancestors[name] - {ROOT}) for name in lesions},
        {name: frozenset(descendants[name]) for name in lesions}, expansion, full_distances,
    )
