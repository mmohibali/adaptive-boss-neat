import unittest
from engine.arena import CombatArena
from engine.bots import (
    DIFFICULTY_PROFILES,
    DodgerBot,
    RusherBot,
    SniperBot,
    create_training_bots,
)


class TestCombatBots(unittest.TestCase):
    def test_all_archetypes_complete_match_and_deal_damage(self) -> None:
        bots = create_training_bots(seed=100, difficulty="normal")
        self.assertEqual(len(bots), 3)

        for bot in bots:
            arena = CombatArena()
            opponent = DodgerBot(seed=999, difficulty="normal")
            while not arena.done:
                p_action = bot.decide(arena, fighter_id="player")
                b_action = opponent.decide(arena, fighter_id="boss")
                arena.step(p_action, b_action)

            self.assertTrue(arena.done)
            self.assertGreater(arena.player.stats.shots_fired, 0)
            self.assertGreater(arena.player.stats.distance_moved, 100.0)

    def test_bot_matches_are_deterministic_with_same_seed(self) -> None:
        outcomes = []
        for _ in range(2):
            arena = CombatArena()
            p_bot = RusherBot(seed=7, difficulty="normal")
            b_bot = SniperBot(seed=8, difficulty="hard")
            while not arena.done:
                arena.step(
                    p_bot.decide(arena, "player"),
                    b_bot.decide(arena, "boss"),
                )
            outcomes.append((
                arena.winner,
                round(arena.player.hp, 4),
                round(arena.boss.hp, 4),
                arena.tick_count,
            ))

        self.assertEqual(outcomes[0], outcomes[1])

    def test_sniper_maintains_greater_distance_than_rusher(self) -> None:
        def average_distance(bot_cls) -> float:
            arena = CombatArena()
            bot = bot_cls(seed=42, difficulty="normal")
            opponent = DodgerBot(seed=10, difficulty="normal")
            total_dist = 0.0
            steps = 180
            for _ in range(steps):
                p_act = bot.decide(arena, "player")
                b_act = opponent.decide(arena, "boss")
                arena.step(p_act, b_act)
                dx = arena.boss.x - arena.player.x
                dy = arena.boss.y - arena.player.y
                total_dist += (dx * dx + dy * dy) ** 0.5
            return total_dist / steps

        self.assertGreater(average_distance(SniperBot), average_distance(RusherBot))

    def test_all_difficulty_tiers_supported_and_validated(self) -> None:
        for tier in DIFFICULTY_PROFILES:
            bots = create_training_bots(seed=12, difficulty=tier)
            self.assertEqual(len(bots), 3)
            self.assertTrue(all(b.difficulty == tier for b in bots))

        with self.assertRaises(ValueError):
            SniperBot(difficulty="impossible")


if __name__ == "__main__":
    unittest.main()