from pathlib import Path
import unittest
import neat
from ai.fitness import evaluate_genome_detailed


CONFIG_PATH = Path(__file__).resolve().parent.parent / "ai" / "neat_config.ini"


class TestNeatPipeline(unittest.TestCase):
    def test_neat_config_loads_and_evaluates_genome(self) -> None:
        neat_config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(CONFIG_PATH),
        )
        # Population initializes neat-python 2.0's InnovationTracker automatically
        population = neat.Population(neat_config)
        sample_genome = next(iter(population.population.values()))

        fitness, reports = evaluate_genome_detailed(sample_genome, neat_config, seed=42)
        self.assertGreater(fitness, 0.0)
        self.assertEqual(len(reports), 6)
        self.assertEqual({r.bot_name.split("#")[0] for r in reports}, {"rusher", "sniper", "dodger"})


if __name__ == "__main__":
    unittest.main()