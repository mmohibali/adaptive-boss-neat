from dataclasses import dataclass
import neat
from engine import config as game_cfg
from engine.arena import CombatArena
from engine.bots import CombatBot, create_training_bots
from engine.entities import Action


@dataclass
class MatchReport:
    """Detailed combat metrics from a single boss vs. bot match."""
    bot_name: str
    winner: str | None
    fitness: float
    damage_dealt: float
    damage_taken: float
    evasions: int
    survival_time: float
    boss_hp_remaining: float


def score_match(arena: CombatArena) -> float:
    """Compute a single-match composite fitness score for the NEAT boss."""
    stats = arena.boss.stats

    # 1. Offensive pressure (damage dealt + efficiency)
    damage_score = stats.damage_dealt * 2.2
    accuracy = (stats.shots_hit / stats.shots_fired) if stats.shots_fired > 0 else 0.0
    accuracy_score = accuracy * 25.0 if stats.shots_hit >= 2 else 0.0

    # 2. Evasion & survival (dodging incoming fire + staying alive)
    evasion_score = min(stats.evasions, 25) * 6.0
    survival_score = stats.survival_time * 0.8
    hp_preservation = (arena.boss.hp / arena.boss.max_hp) * 35.0

    # 3. Victory bonus (rewards finishing the opponent cleanly and quickly)
    win_bonus = 0.0
    if arena.winner == "boss":
        time_left_ratio = max(0.0, 1.0 - (arena.elapsed_time / game_cfg.MAX_MATCH_DURATION))
        win_bonus = 140.0 + (time_left_ratio * 60.0)
    elif arena.winner == "draw":
        win_bonus = 20.0

    # 4. Penalties to prevent passive corner-camping or standing still
    wall_penalty = stats.wall_hug_time * 14.0
    damage_penalty = stats.damage_taken * 0.4
    inactivity_penalty = 20.0 if stats.distance_moved < 120.0 else 0.0

    raw_score = (
        damage_score
        + accuracy_score
        + evasion_score
        + survival_score
        + hp_preservation
        + win_bonus
        - wall_penalty
        - damage_penalty
        - inactivity_penalty
    )
    # Clamp at a small positive floor so NEAT species reproduction stays stable
    return max(0.1, raw_score)


def run_match_against_bot(
    net: neat.nn.FeedForwardNetwork,
    bot: CombatBot,
    swap_sides: bool = False,
) -> MatchReport:
    """Simulate one full headless combat match between a NEAT network and a bot."""
    arena = CombatArena(record_events=False)
    arena.reset(swap_sides=swap_sides)
    bot.reset()

    while not arena.done:
        sensors = arena.get_sensors("boss")
        outputs = net.activate(sensors)
        boss_action = Action.from_network_output(outputs)
        bot_action = bot.decide(arena, fighter_id="player")
        arena.step(bot_action, boss_action)

    fitness = score_match(arena)
    return MatchReport(
        bot_name=bot.name,
        winner=arena.winner,
        fitness=fitness,
        damage_dealt=arena.boss.stats.damage_dealt,
        damage_taken=arena.boss.stats.damage_taken,
        evasions=arena.boss.stats.evasions,
        survival_time=arena.boss.stats.survival_time,
        boss_hp_remaining=arena.boss.hp,
    )


def evaluate_genome_detailed(
    genome: neat.DefaultGenome,
    neat_config: neat.Config,
    seed: int = 42,
) -> tuple[float, list[MatchReport]]:
    """Evaluate a genome against all 3 opponent archetypes (with mirrored spawn on Sniper)."""
    net = neat.nn.FeedForwardNetwork.create(genome, neat_config)
    bots = create_training_bots(seed=seed)
    reports = [
        run_match_against_bot(net, bot, swap_sides=(bot.name == "sniper"))
        for bot in bots
    ]

    avg_fitness = sum(r.fitness for r in reports) / len(reports)
    enabled_conns = sum(1 for c in genome.connections.values() if c.enabled)
    complexity_penalty = 0.03 * enabled_conns
    return max(0.1, avg_fitness - complexity_penalty), reports


def evaluate_genome(genome: neat.DefaultGenome, neat_config: neat.Config) -> float:
    """Top-level multiprocessing-safe fitness function for neat.ParallelEvaluator."""
    fitness, _ = evaluate_genome_detailed(genome, neat_config, seed=42)
    return fitness