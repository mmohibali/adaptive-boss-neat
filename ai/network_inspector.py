from collections import deque
from dataclasses import dataclass
import math
import neat
from neat.graphs import required_for_output


SENSOR_LABELS = [
    "Enemy dX", "Enemy dY", "Enemy vX", "Enemy vY",
    "Proj1 dX", "Proj1 dY", "Proj1 vX", "Proj1 vY",
    "Proj2 dX", "Proj2 dY", "Proj2 vX", "Proj2 vY",
    "Wall X", "Wall Y", "Dash Rdy", "Boss HP",
]

OUTPUT_LABELS = [
    "Move X", "Move Y", "Fire", "Dash", "Spread",
]


def _apply_activation(name: str, z: float) -> float:
    """Exact match for neat-python's built-in activation scaling."""
    if name == "tanh":
        z = max(-60.0, min(60.0, 2.5 * z))
        return math.tanh(z)
    if name == "sigmoid":
        z = max(-60.0, min(60.0, 5.0 * z))
        return 1.0 / (1.0 + math.exp(-z))
    if name == "relu":
        return z if z > 0.0 else 0.0
    return math.tanh(max(-60.0, min(60.0, 2.5 * z)))


@dataclass
class NodeSpec:
    node_id: int
    bias: float
    response: float
    activation: str
    incoming: list[tuple[int, float]]  # (source_node_id, weight)


class InspectableNetwork:
    """Feed-forward network that exposes live node activations and layer geometry."""

    def __init__(
        self,
        input_ids: list[int],
        output_ids: list[int],
        eval_nodes: list[NodeSpec],
        connections: list[tuple[int, int, float]],
        layer_map: dict[int, int],
    ) -> None:
        self.input_ids = input_ids
        self.output_ids = output_ids
        self.eval_nodes = eval_nodes
        self.connections = connections  # All active (in_id, out_id, weight) edges
        self.layer_map = layer_map      # node_id -> visual column index
        self.node_values: dict[int, float] = {nid: 0.0 for nid in layer_map}

    @classmethod
    def from_genome(
        cls,
        genome: neat.DefaultGenome,
        neat_config: neat.Config,
    ) -> "InspectableNetwork":
        """Build an InspectableNetwork directly from a neat-python genome."""
        gcfg = neat_config.genome_config
        input_ids = list(gcfg.input_keys)
        output_ids = list(gcfg.output_keys)

        enabled_conns = [
            (cg.key[0], cg.key[1], cg.weight)
            for cg in genome.connections.values()
            if cg.enabled
        ]
        # Prune dead-end nodes not connected to any output
        required = required_for_output(input_ids, output_ids, [(a, b) for a, b, _ in enabled_conns])
        active_set = set(input_ids) | required

        # Build adjacency for topological evaluation & visual layer depth
        incoming_map: dict[int, list[tuple[int, float]]] = {nid: [] for nid in required}
        outgoing_map: dict[int, list[int]] = {nid: [] for nid in active_set}
        active_conns: list[tuple[int, int, float]] = []

        for src, dst, weight in enabled_conns:
            if src in active_set and dst in required:
                incoming_map[dst].append((src, weight))
                outgoing_map[src].append(dst)
                active_conns.append((src, dst, weight))

        # Topological sort + longest-path depth for clean left-to-right HUD layers
        in_degree = {nid: 0 for nid in active_set}
        for src, dst, _ in active_conns:
            in_degree[dst] += 1

        depth: dict[int, int] = {nid: 0 for nid in input_ids}
        queue = deque([nid for nid in active_set if in_degree[nid] == 0])
        topo_order: list[int] = []

        while queue:
            curr = queue.popleft()
            topo_order.append(curr)
            curr_depth = depth.get(curr, 0)
            for nxt in outgoing_map.get(curr, []):
                depth[nxt] = max(depth.get(nxt, 0), curr_depth + 1)
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        # Ensure every required node is included even if disconnected
        for nid in required:
            if nid not in topo_order:
                topo_order.append(nid)
                depth.setdefault(nid, 1)

        # Pin all outputs cleanly to the rightmost visual column
        hidden_ids = [nid for nid in required if nid not in output_ids]
        max_hidden_depth = max((depth.get(nid, 1) for nid in hidden_ids), default=0)
        output_layer = max_hidden_depth + 1

        layer_map: dict[int, int] = {}
        for nid in input_ids:
            layer_map[nid] = 0
        for nid in hidden_ids:
            layer_map[nid] = max(1, depth.get(nid, 1))
        for nid in output_ids:
            layer_map[nid] = output_layer

        eval_nodes: list[NodeSpec] = []
        for nid in topo_order:
            if nid in required:
                ng = genome.nodes[nid]
                eval_nodes.append(
                    NodeSpec(
                        node_id=nid,
                        bias=ng.bias,
                        response=ng.response,
                        activation=ng.activation,
                        incoming=incoming_map[nid],
                    )
                )

        return cls(
            input_ids=input_ids,
            output_ids=output_ids,
            eval_nodes=eval_nodes,
            connections=active_conns,
            layer_map=layer_map,
        )

    @property
    def num_hidden(self) -> int:
        return sum(
            1 for nid in self.layer_map
            if nid not in self.input_ids and nid not in self.output_ids
        )

    def activate(self, inputs: list[float]) -> list[float]:
        """Run forward pass and store every node's activation for HUD rendering."""
        for nid, val in zip(self.input_ids, inputs):
            self.node_values[nid] = float(val)

        for node in self.eval_nodes:
            total = sum(self.node_values.get(src, 0.0) * w for src, w in node.incoming)
            z = node.bias + node.response * total
            self.node_values[node.node_id] = _apply_activation(node.activation, z)

        return [self.node_values.get(oid, 0.0) for oid in self.output_ids]