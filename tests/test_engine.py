import time
import unittest
from engine import config
from engine.arena import CombatArena
from engine.entities import Action, Projectile


class TestCombatArena(unittest.TestCase):
    def test_sensor_vector_shape_and_bounds(self) -> None:
        arena = CombatArena()
        sensors = arena.get_sensors("boss")
        self.assertEqual(len(sensors), config.NUM_SENSORS)
        for val in sensors:
            self.assertGreaterEqual(val, -1.0)
            self.assertLessEqual(val, 1.0)

    def test_dash_invulnerability_prevents_damage_and_counts_evasion(self) -> None:
        arena = CombatArena(record_events=True)
        # Place a player projectile directly onto the boss
        arena.projectiles.append(
            Projectile(
                owner_id="player",
                x=arena.boss.x - 5.0,
                y=arena.boss.y,
                vx=config.PROJ_SPEED,
                vy=0.0,
            )
        )
        # Boss dashes on this exact tick
        events = arena.step(Action(), Action(dash=True, move_y=-1.0))
        self.assertEqual(arena.boss.hp, config.FIGHTER_MAX_HP)
        self.assertGreaterEqual(arena.boss.stats.evasions, 1)
        self.assertTrue(any(e.kind == "dash" for e in events))

    def test_spread_shot_spawns_five_projectiles(self) -> None:
        arena = CombatArena()
        arena.step(Action(), Action(spread=True))
        boss_shots = [p for p in arena.projectiles if p.owner_id == "boss"]
        self.assertEqual(len(boss_shots), config.SPREAD_COUNT)

    def test_primary_shot_deals_damage(self) -> None:
        arena = CombatArena()
        # Player shoots straight at stationary boss until hit
        arena.step(Action(fire=True), Action())
        for _ in range(120):
            arena.step(Action(), Action())
            if arena.boss.hp < config.FIGHTER_MAX_HP:
                break
        self.assertLess(arena.boss.hp, config.FIGHTER_MAX_HP)
        self.assertEqual(arena.player.stats.damage_dealt, config.PROJ_DAMAGE)

    def test_headless_simulation_throughput(self) -> None:
        """Ensure 1 full 45-second match simulates in a fraction of a second."""
        arena = CombatArena(record_events=False)
        start = time.perf_counter()
        while not arena.done:
            arena.step(Action(move_x=0.5, fire=True), Action(move_y=0.5, fire=True))
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 0.25)


if __name__ == "__main__":
    unittest.main()