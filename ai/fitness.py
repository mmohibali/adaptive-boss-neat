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
    """Compute a single-match fitness score rewarding 2D maneuvering, dodging, and KOs."""
    stats = arena.boss.stats

    damage_score = stats.damage_dealt * 2.8
    accuracy = (stats.shots_hit / stats.shots_fired) if stats.shots_fired > 0 else 0.0
    accuracy_score = accuracy * 25.0 if stats.shots_hit >= 2 else 0.0

    # Reward balanced 2D movement and explicitly penalize single-axis shuffling
    min_axis = min(stats.x_travel, stats.y_travel)
    max_axis = max(1.0, max(stats.x_travel, stats.y_travel))
    axis_balance = min_axis / max_axis
    mobility_2d_score = min(min_axis / 10.0, 55.0)
    axis_lock_penalty = 45.0 if (stats.distance_moved > 150.0 and axis_balance < 0.25) else 0.0

    center_score = min(stats.center_time * 2.0, 30.0)
    evasion_score = min(stats.evasions, 12) * 3.5
    hp_preservation = (arena.boss.hp / arena.boss.max_hp) * 45.0

    win_bonus = 0.0
    if arena.winner == "boss":
        time_left_ratio = max(0.0, 1.0 - (arena.elapsed_time / game_cfg.MAX_MATCH_DURATION))
        win_bonus = 180.0 + (time_left_ratio * 70.0)
    elif arena.winner == "draw":
        win_bonus = 20.0

    wall_penalty = stats.wall_hug_time * 12.0
    damage_penalty = stats.damage_taken * 0.45
    inactivity_penalty = 30.0 if stats.distance_moved < 180.0 else 0.0

    raw_score = (
        damage_score
        + accuracy_score
        + mobility_2d_score
        + center_score
        + evasion_score
        + hp_preservation
        + win_bonus
        - wall_penalty
        - damage_penalty
        - inactivity_penalty
        - axis_lock_penalty
    )
    return max(0.1, raw_score)


def run_match_against_bot(
    net: neat.nn.FeedForwardNetwork,
    bot: CombatBot,
    spawn_index: int = 0,
) -> MatchReport:
    """Simulate one full headless combat match between a NEAT network and a bot."""
    arena = CombatArena(record_events=False)
    arena.reset(spawn_index=spawn_index)
    bot.reset()

    while not arena.done:
        sensors = arena.get_sensors("boss")
        outputs = net.activate(sensors)
        boss_action = Action.from_network_output(outputs)
        bot_action = bot.decide(arena, fighter_id="player")
        arena.step(bot_action, boss_action)

    fitness = score_match(arena)
    return MatchReport(
        bot_name=f"{bot.name}#S{spawn_index}",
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
    difficulty: str = "normal",
) -> tuple[float, list[MatchReport]]:
    """Evaluate a genome across all 3 archetypes on mirrored spawn sides (6 matches)."""
    net = neat.nn.FeedForwardNetwork.create(genome, neat_config)
    reports: list[MatchReport] = []

    bots_a = create_training_bots(seed=seed, difficulty=difficulty)
    bots_b = create_training_bots(seed=seed + 101, difficulty=difficulty)
    for idx, bot in enumerate(bots_a):
        reports.append(run_match_against_bot(net, bot, spawn_index=(idx % 2) * 2))
    for idx, bot in enumerate(bots_b):
        reports.append(run_match_against_bot(net, bot, spawn_index=(idx % 2) * 2 + 1))

    avg_fitness = sum(r.fitness for r in reports) / len(reports)
    min_fitness = min(r.fitness for r in reports)
    wins = sum(1 for r in reports if r.winner == "boss")
    win_consistency_bonus = (wins / len(reports)) * 60.0

    blended = (0.65 * avg_fitness) + (0.35 * min_fitness) + win_consistency_bonus
    return max(0.1, blended), reports


def evaluate_genome_multi_seed(
    genome: neat.DefaultGenome,
    neat_config: neat.Config,
    seeds: tuple[int, ...] = (1001, 2002, 3003),
    difficulty: str = "normal",
) -> tuple[float, list[MatchReport]]:
    """Evaluate true out-of-sample generalization across multiple unseen seeds (18 matches)."""
    all_reports: list[MatchReport] = []
    seed_scores: list[float] = []
    for s in seeds:
        score, reps = evaluate_genome_detailed(genome, neat_config, seed=s, difficulty=difficulty)
        seed_scores.append(score)
        all_reports.extend(reps)
    return sum(seed_scores) / len(seed_scores), all_reports


def evaluate_genome_job(
    args: tuple[neat.DefaultGenome, neat.Config, int],
) -> float:
    """Top-level multiprocessing-safe worker accepting a per-generation rotating seed."""
    genome, neat_config, seed = args
    fitness, _ = evaluate_genome_detailed(genome, neat_config, seed=seed, difficulty="normal")
    return fitness


def evaluate_genome_validation_job(
    args: tuple[neat.DefaultGenome, neat.Config, tuple[int, ...]],
) -> float:
    """Top-level worker for parallel held-out multi-seed champion selection."""
    genome, neat_config, seeds = args
    fitness, _ = evaluate_genome_multi_seed(genome, neat_config, seeds=seeds, difficulty="normal")
    return fitness


def evaluate_genome(genome: neat.DefaultGenome, neat_config: neat.Config) -> float:
    """Standard single-seed evaluator kept for compatibility."""
    fitness, _ = evaluate_genome_detailed(genome, neat_config, seed=42, difficulty="normal")
    return fitness