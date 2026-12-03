"""Usage:
    python -m ai.train --generations 40
    python -m ai.train --generations 5 --workers 4
"""

import argparse
import json
import multiprocessing
from pathlib import Path
import pickle
import time
import neat
from ai.fitness import evaluate_genome, evaluate_genome_detailed


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "ai" / "neat_config.ini"
MODELS_DIR = PROJECT_ROOT / "models"


class EvolutionHistoryReporter(neat.reporting.BaseReporter):
    """Captures generation-by-generation metrics for Matplotlib analytics."""

    def __init__(self) -> None:
        self.generation = 0
        self.history: list[dict] = []

    def start_generation(self, generation: int) -> None:
        self.generation = generation

    def post_evaluate(self, config, population, species, best_genome) -> None:
        fitnesses = [g.fitness for g in population.values() if g.fitness is not None]
        mean_fit = sum(fitnesses) / len(fitnesses) if fitnesses else 0.0
        enabled_conns = sum(1 for c in best_genome.connections.values() if c.enabled)
        hidden_nodes = max(0, len(best_genome.nodes) - config.genome_config.num_outputs)

        record = {
            "generation": self.generation,
            "best_fitness": round(best_genome.fitness, 2),
            "mean_fitness": round(mean_fit, 2),
            "species_count": len(species.species),
            "best_hidden_nodes": hidden_nodes,
            "best_enabled_connections": enabled_conns,
        }
        self.history.append(record)
        print(
            f"[Gen {self.generation:03d}] "
            f"Best: {record['best_fitness']:6.2f} | "
            f"Mean: {record['mean_fitness']:6.2f} | "
            f"Species: {record['species_count']:2d} | "
            f"Champion Topology: {hidden_nodes} hidden, {enabled_conns} conns"
        )


def train(
    generations: int = 40,
    workers: int | None = None,
    config_path: Path = DEFAULT_CONFIG,
    output_dir: Path = MODELS_DIR,
) -> tuple[neat.DefaultGenome, list[dict]]:
    """Run parallel NEAT evolution and save the champion genome + history."""
    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )

    population = neat.Population(neat_config)
    history_reporter = EvolutionHistoryReporter()
    population.add_reporter(history_reporter)

    num_workers = workers or max(1, multiprocessing.cpu_count() - 1)
    print(f"Starting NEAT evolution: {generations} generations across {num_workers} CPU workers...")
    start_time = time.perf_counter()

    with neat.ParallelEvaluator(num_workers, evaluate_genome) as evaluator:
        champion = population.run(evaluator.evaluate, generations)

    elapsed = time.perf_counter() - start_time
    print(f"\nEvolution complete in {elapsed:.1f}s! Champion fitness: {champion.fitness:.2f}")

    # Run a final breakdown against all 3 archetypes
    _, reports = evaluate_genome_detailed(champion, neat_config, seed=42)
    print("\nChampion Matchup Breakdown:")
    for r in reports:
        print(
            f"  vs {r.bot_name.capitalize():7s} | Winner: {str(r.winner):6s} | "
            f"Dmg Dealt: {r.damage_dealt:5.1f} | Evasions: {r.evasions:2d} | "
            f"Boss HP Left: {r.boss_hp_remaining:5.1f} | Score: {r.fitness:6.2f}"
        )

    # Persist artifacts
    output_dir.mkdir(parents=True, exist_ok=True)
    champion_pkl = output_dir / "champion_genome.pkl"
    with open(champion_pkl, "wb") as f:
        pickle.dump(champion, f)

    history_path = output_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_reporter.history, f, indent=2)

    print(f"\nSaved champion genome -> {champion_pkl}")
    print(f"Saved training history -> {history_path}")
    return champion, history_reporter.history


def main() -> None:
    parser = argparse.ArgumentParser(description="Evolve an Adaptive Boss using NEAT.")
    parser.add_argument("--generations", type=int, default=40, help="Number of NEAT generations.")
    parser.add_argument("--workers", type=int, default=None, help="Number of CPU worker processes.")
    args = parser.parse_args()
    train(generations=args.generations, workers=args.workers)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()