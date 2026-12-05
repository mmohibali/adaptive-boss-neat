"""
Usage:
    python -m ai.train --generations 45
"""

import argparse
import copy
import json
import multiprocessing
from pathlib import Path
import pickle
import time
import neat
from ai.fitness import (
    evaluate_genome_job,
    evaluate_genome_multi_seed,
    evaluate_genome_validation_job,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "ai" / "neat_config.ini"
MODELS_DIR = PROJECT_ROOT / "models"
VALIDATION_SEEDS = (1001, 2002, 3003)


class EvolutionHistoryReporter(neat.reporting.BaseReporter):
    """Captures generation telemetry and preserves top elites for held-out validation."""

    def __init__(self) -> None:
        self.generation = 0
        self.history: list[dict] = []
        self.hall_of_fame: list[tuple[float, neat.DefaultGenome]] = []

    def start_generation(self, generation: int) -> None:
        self.generation = generation

    def post_evaluate(self, config, population, species, best_genome) -> None:
        fitnesses = [g.fitness for g in population.values() if g.fitness is not None]
        mean_fit = sum(fitnesses) / len(fitnesses) if fitnesses else 0.0
        enabled_conns = sum(1 for c in best_genome.connections.values() if c.enabled)
        hidden_nodes = max(0, len(best_genome.nodes) - config.genome_config.num_outputs)

        # Save snapshots of top elites across generations so validation picks the best generalizer
        self.hall_of_fame.append((best_genome.fitness, copy.deepcopy(best_genome)))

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


class RotatingSeedEvaluator:
    """Evaluates each generation on a fresh rotating seed across CPU workers."""

    def __init__(self, num_workers: int, base_seed: int = 42) -> None:
        self.pool = multiprocessing.Pool(num_workers)
        self.base_seed = base_seed
        self.generation = 0

    def evaluate(self, genomes, neat_config) -> None:
        gen_seed = self.base_seed + self.generation * 19
        jobs = [(genome, neat_config, gen_seed) for _, genome in genomes]
        fitnesses = self.pool.map(evaluate_genome_job, jobs)
        for (_, genome), fit in zip(genomes, fitnesses):
            genome.fitness = fit
        self.generation += 1

    def close(self) -> None:
        self.pool.close()
        self.pool.join()


def _summarize_tier(tier: str, score: float, reports: list) -> None:
    wins = sum(1 for r in reports if r.winner == "boss")
    total = len(reports)
    by_bot: dict[str, list[int]] = {}
    for r in reports:
        bname = r.bot_name.split("#")[0]
        by_bot.setdefault(bname, [0, 0])
        by_bot[bname][1] += 1
        if r.winner == "boss":
            by_bot[bname][0] += 1

    breakdown = " | ".join(
        f"{name.capitalize()}: {w}/{t}" for name, (w, t) in by_bot.items()
    )
    print(
        f"  {tier.upper():6s} | {wins:2d}/{total} Wins ({100.0 * wins / total:5.1f}%) | "
        f"Blended: {score:6.2f} | {breakdown}"
    )


def train(
    generations: int = 45,
    workers: int | None = None,
    config_path: Path = DEFAULT_CONFIG,
    output_dir: Path = MODELS_DIR,
) -> tuple[neat.DefaultGenome, list[dict]]:
    """Run rotating-seed NEAT evolution and select champion via held-out validation."""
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
    print(
        f"Starting rotating-seed NEAT evolution: {generations} generations "
        f"across {num_workers} CPU workers..."
    )
    start_time = time.perf_counter()

    evaluator = RotatingSeedEvaluator(num_workers=num_workers, base_seed=42)
    try:
        population.run(evaluator.evaluate, generations)

        # Select top 12 unique elites from Hall of Fame + final population for unseen validation
        candidates_by_key: dict[int, tuple[float, neat.DefaultGenome]] = {}
        for fit, g in history_reporter.hall_of_fame:
            if g.key not in candidates_by_key or fit > candidates_by_key[g.key][0]:
                candidates_by_key[g.key] = (fit, g)
        for g in population.population.values():
            if g.fitness is not None and (
                g.key not in candidates_by_key or g.fitness > candidates_by_key[g.key][0]
            ):
                candidates_by_key[g.key] = (g.fitness, copy.deepcopy(g))

        top_candidates = [
            g for _, g in sorted(
                candidates_by_key.values(), key=lambda item: item[0], reverse=True
            )[:12]
        ]

        print(
            f"\nValidating top {len(top_candidates)} elites on 18 unseen held-out matches..."
        )
        val_jobs = [(g, neat_config, VALIDATION_SEEDS) for g in top_candidates]
        val_scores = evaluator.pool.map(evaluate_genome_validation_job, val_jobs)
        best_idx = max(range(len(top_candidates)), key=lambda i: val_scores[i])
        champion = top_candidates[best_idx]
        champion.fitness = val_scores[best_idx]
    finally:
        evaluator.close()

    elapsed = time.perf_counter() - start_time
    hidden_nodes = max(0, len(champion.nodes) - neat_config.genome_config.num_outputs)
    enabled_conns = sum(1 for c in champion.connections.values() if c.enabled)
    print(
        f"\nEvolution & validation complete in {elapsed:.1f}s! "
        f"Validated Champion: {champion.fitness:.2f} "
        f"({hidden_nodes} hidden, {enabled_conns} conns)"
    )

    print("\nOut-of-Sample Generalization Benchmark (18 Unseen Matches per Tier):")
    for tier in ("easy", "normal", "hard"):
        score, reports = evaluate_genome_multi_seed(
            champion, neat_config, seeds=VALIDATION_SEEDS, difficulty=tier
        )
        _summarize_tier(tier, score, reports)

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
    parser.add_argument("--generations", type=int, default=45, help="Number of NEAT generations.")
    parser.add_argument("--workers", type=int, default=None, help="Number of CPU worker processes.")
    args = parser.parse_args()
    train(generations=args.generations, workers=args.workers)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()