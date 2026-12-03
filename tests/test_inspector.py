"""Verify InspectableNetwork matches neat-python's FeedForwardNetwork identically."""

from pathlib import Path
import random
import unittest
import neat
from ai.network_inspector import InspectableNetwork


CONFIG_PATH = Path(__file__).resolve().parent.parent / "ai" / "neat_config.ini"


class TestNetworkInspector(unittest.TestCase):
    def test_matches_neat_feed_forward_output(self) -> None:
        neat_config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(CONFIG_PATH),
        )
        pop = neat.Population(neat_config)
        rng = random.Random(123)

        # Test across multiple genomes (including mutated topologies with hidden nodes)
        for genome in list(pop.population.values())[:5]:
            genome.mutate(neat_config.genome_config)
            official = neat.nn.FeedForwardNetwork.create(genome, neat_config)
            inspector = InspectableNetwork.from_genome(genome, neat_config)

            sample_inputs = [rng.uniform(-1.0, 1.0) for _ in range(16)]
            out_official = official.activate(sample_inputs)
            out_inspector = inspector.activate(sample_inputs)

            for a, b in zip(out_official, out_inspector):
                self.assertAlmostEqual(a, b, places=7)


if __name__ == "__main__":
    unittest.main()