import math
from dataclasses import dataclass, field
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PCNode:
    kind: str
    scope: Tuple[int, ...] = ()
    children: List[int] = field(default_factory=list)
    weights: List[float] = field(default_factory=list)
    distribution: Optional[np.ndarray] = None
    variable: Optional[int] = None


class ProbabilisticCircuit:
    def __init__(self, cardinalities: Dict[int, int]):
        self.cardinalities = dict(cardinalities)
        self.nodes: List[PCNode] = []
        self.root: Optional[int] = None

    def add_input(self, variable: int, distribution: np.ndarray) -> int:
        distribution = np.asarray(distribution, dtype=np.float64)
        distribution = distribution / distribution.sum()
        node = PCNode(
            kind="input",
            scope=(variable,),
            distribution=distribution,
            variable=variable,
        )
        self.nodes.append(node)
        return len(self.nodes) - 1

    def add_sum(self, children: List[int], weights: List[float]) -> int:
        weights_array = np.asarray(weights, dtype=np.float64)
        weights_array = weights_array / weights_array.sum()
        scopes = [self.nodes[child].scope for child in children]
        if any(scope != scopes[0] for scope in scopes):
            raise ValueError("Sum node children must share the same scope")
        node = PCNode(
            kind="sum",
            scope=scopes[0],
            children=list(children),
            weights=[float(weight) for weight in weights_array],
        )
        self.nodes.append(node)
        return len(self.nodes) - 1

    def add_product(self, children: List[int]) -> int:
        scopes: List[int] = []
        for child in children:
            for variable in self.nodes[child].scope:
                if variable in scopes:
                    raise ValueError("Product node children must be decomposable")
                scopes.append(variable)
        node = PCNode(
            kind="product",
            scope=tuple(sorted(scopes)),
            children=list(children),
        )
        self.nodes.append(node)
        return len(self.nodes) - 1

    def topological_order(self) -> List[int]:
        indegree = [0] * len(self.nodes)
        for node in self.nodes:
            for child in node.children:
                indegree[child] += 1
        queue = [index for index, degree in enumerate(indegree) if degree == 0]
        order: List[int] = []
        while queue:
            node_index = queue.pop(0)
            order.append(node_index)
            for child in self.nodes[node_index].children:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if len(order) != len(self.nodes):
            raise ValueError("Circuit graph contains a cycle")
        return order

    def top_down_probabilities(self) -> np.ndarray:
        if self.root is None:
            raise ValueError("Root node is not set")
        top_down = np.zeros(len(self.nodes), dtype=np.float64)
        top_down[self.root] = 1.0
        for node_index in self.topological_order():
            node = self.nodes[node_index]
            value = top_down[node_index]
            if node.kind == "sum":
                for child, weight in zip(node.children, node.weights):
                    top_down[child] += value * weight
            elif node.kind == "product":
                for child in node.children:
                    top_down[child] += value
        return top_down

    def latent_entropy(self, top_down: Optional[np.ndarray] = None) -> float:
        if top_down is None:
            top_down = self.top_down_probabilities()
        total = 0.0
        for node_index, node in enumerate(self.nodes):
            if node.kind != "sum":
                continue
            weight_td = top_down[node_index]
            for weight in node.weights:
                if weight > 0:
                    total -= weight_td * weight * math.log(weight)
        return float(total)

    def conditional_entropy(self, top_down: Optional[np.ndarray] = None) -> float:
        if top_down is None:
            top_down = self.top_down_probabilities()
        total = 0.0
        for node_index, node in enumerate(self.nodes):
            if node.kind != "input":
                continue
            distribution = node.distribution
            mask = distribution > 0
            entropy = float(-(distribution[mask] * np.log(distribution[mask])).sum())
            total += top_down[node_index] * entropy
        return float(total)

    def _local_inputs_from(self, start: int) -> List[int]:
        collected: List[int] = []
        stack = [start]
        while stack:
            node_index = stack.pop()
            node = self.nodes[node_index]
            if node.kind == "sum":
                continue
            if node.kind == "input":
                collected.append(node_index)
            else:
                stack.extend(node.children)
        return collected

    def local_selection_entropy(self, node_index: int) -> float:
        node = self.nodes[node_index]
        if node.kind != "sum":
            raise ValueError("Local selection entropy is defined on sum nodes")
        child_local_inputs = [
            self._local_inputs_from(child) for child in node.children
        ]
        local_variables = sorted(
            {
                self.nodes[input_index].variable
                for inputs in child_local_inputs
                for input_index in inputs
            }
        )
        if not local_variables:
            return float(
                -sum(weight * math.log(weight) for weight in node.weights if weight > 0)
            )
        ranges = [range(self.cardinalities[var]) for var in local_variables]
        joint_entropy = 0.0
        marginal_entropy = 0.0
        for values in product(*ranges):
            assignment = dict(zip(local_variables, values))
            marginal_probability = 0.0
            for weight, inputs in zip(node.weights, child_local_inputs):
                probability = weight
                for input_index in inputs:
                    input_node = self.nodes[input_index]
                    probability *= float(
                        input_node.distribution[assignment[input_node.variable]]
                    )
                if probability > 0:
                    joint_entropy -= probability * math.log(probability)
                    marginal_probability += probability
            if marginal_probability > 0:
                marginal_entropy -= marginal_probability * math.log(marginal_probability)
        return float(joint_entropy - marginal_entropy)

    def approximate_entropy_bounds(
        self,
    ) -> Tuple[float, float, float, float, float]:
        top_down = self.top_down_probabilities()
        latent = self.latent_entropy(top_down)
        conditional = self.conditional_entropy(top_down)
        local_total = 0.0
        for node_index, node in enumerate(self.nodes):
            if node.kind == "sum":
                local_total += top_down[node_index] * self.local_selection_entropy(
                    node_index
                )
        upper = latent + conditional
        lower = upper - local_total
        return latent, conditional, local_total, lower, upper

    def probability(self, assignment: Tuple[int, ...]) -> float:
        cache: Dict[int, float] = {}

        def evaluate(node_index: int) -> float:
            if node_index in cache:
                return cache[node_index]
            node = self.nodes[node_index]
            if node.kind == "input":
                value = float(node.distribution[assignment[node.variable]])
            elif node.kind == "sum":
                value = sum(
                    weight * evaluate(child)
                    for child, weight in zip(node.children, node.weights)
                )
            else:
                value = 1.0
                for child in node.children:
                    value *= evaluate(child)
            cache[node_index] = float(value)
            return cache[node_index]

        return evaluate(self.root)

    def exact_entropy(self) -> float:
        if self.root is None:
            raise ValueError("Root node is not set")
        scope = sorted(self.nodes[self.root].scope)
        ranges = [range(self.cardinalities[var]) for var in scope]
        entropy = 0.0
        for values in product(*ranges):
            full = [0] * (max(self.cardinalities) + 1)
            for var, value in zip(scope, values):
                full[var] = value
            probability = self.probability(tuple(full))
            if probability > 0:
                entropy -= probability * math.log(probability)
        return float(entropy)


def build_hmm_circuit_with_length(
    initial: np.ndarray,
    transition: np.ndarray,
    emission: np.ndarray,
    length: int,
) -> ProbabilisticCircuit:
    initial = np.asarray(initial, dtype=np.float64)
    transition = np.asarray(transition, dtype=np.float64)
    emission = np.asarray(emission, dtype=np.float64)
    states = transition.shape[0]
    vocabulary = emission.shape[1]
    circuit = ProbabilisticCircuit({time_index: vocabulary for time_index in range(length)})
    inputs = [
        [
            circuit.add_input(time_index, emission[state])
            for state in range(states)
        ]
        for time_index in range(length)
    ]
    products: List[List[int]] = [[0] * states for _ in range(length)]
    transition_sums: List[List[int]] = [[-1] * states for _ in range(length)]
    for time_index in range(length - 1, -1, -1):
        for state in range(states):
            children = [inputs[time_index][state]]
            if time_index < length - 1:
                children.append(transition_sums[time_index + 1][state])
            products[time_index][state] = circuit.add_product(children)
        if time_index > 0:
            for previous_state in range(states):
                transition_sums[time_index][previous_state] = circuit.add_sum(
                    products[time_index],
                    list(transition[previous_state]),
                )
    circuit.root = circuit.add_sum(
        products[0],
        list(initial),
    )
    return circuit
