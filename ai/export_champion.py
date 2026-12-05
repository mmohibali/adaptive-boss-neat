"""Usage:
    python -m ai.export_champion
"""

import json
from pathlib import Path
import pickle
import shutil
import neat
from ai.fitness import evaluate_genome_multi_seed
from ai.network_inspector import InspectableNetwork, OUTPUT_LABELS, SENSOR_LABELS


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NEAT_CONFIG_PATH = PROJECT_ROOT / "ai" / "neat_config.ini"
CHAMPION_PKL_PATH = PROJECT_ROOT / "models" / "champion_genome.pkl"
HISTORY_JSON_PATH = PROJECT_ROOT / "models" / "training_history.json"
MODELS_JSON_OUT = PROJECT_ROOT / "models" / "champion_genome.json"
WEB_JSON_OUT = PROJECT_ROOT / "web" / "champion_genome.json"


def export_champion(
    genome_path: Path = CHAMPION_PKL_PATH,
    config_path: Path = NEAT_CONFIG_PATH,
    output_path: Path = MODELS_JSON_OUT,
    copy_to_web: bool = True,
) -> dict:
    """Serialize the champion NEAT network + metadata into JSON for HTML5 inference."""
    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )

    with open(genome_path, "rb") as f:
        genome = pickle.load(f)

    inspector = InspectableNetwork.from_genome(genome, neat_config)
    fitness, reports = evaluate_genome_multi_seed(
        genome, neat_config, seeds=(1001, 2002, 3003), difficulty="normal"
    )

    generations_trained = 0
    if HISTORY_JSON_PATH.exists():
        with open(HISTORY_JSON_PATH, "r", encoding="utf-8") as f:
            history = json.load(f)
            generations_trained = len(history)

    payload = {
        "metadata": {
            "fitness": round(fitness, 2),
            "generations_trained": generations_trained,
            "num_inputs": len(inspector.input_ids),
            "num_hidden": inspector.num_hidden,
            "num_outputs": len(inspector.output_ids),
            "num_connections": len(inspector.connections),
            "sensor_labels": SENSOR_LABELS,
            "output_labels": OUTPUT_LABELS,
            "matchups": [
                {
                    "bot": r.bot_name,
                    "winner": r.winner,
                    "damage_dealt": round(r.damage_dealt, 1),
                    "evasions": r.evasions,
                    "boss_hp_remaining": round(r.boss_hp_remaining, 1),
                    "score": round(r.fitness, 2),
                }
                for r in reports
            ],
        },
        "input_ids": inspector.input_ids,
        "output_ids": inspector.output_ids,
        "layer_map": {str(k): v for k, v in inspector.layer_map.items()},
        "eval_nodes": [
            {
                "id": node.node_id,
                "bias": round(node.bias, 6),
                "response": round(node.response, 6),
                "activation": node.activation,
                "incoming": [[src, round(w, 6)] for src, w in node.incoming],
            }
            for node in inspector.eval_nodes
        ],
        "connections": [
            {"from": src, "to": dst, "weight": round(w, 6)}
            for src, dst, w in inspector.connections
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if copy_to_web:
        WEB_JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_path, WEB_JSON_OUT)
        print(f"Copied champion JSON -> {WEB_JSON_OUT}")

    print(
        f"Exported champion JSON -> {output_path} "
        f"(fitness={payload['metadata']['fitness']}, "
        f"hidden={inspector.num_hidden}, conns={len(inspector.connections)})"
    )
    return payload


if __name__ == "__main__":
    export_champion()