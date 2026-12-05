# Adaptive Boss Arena — Neuroevolution (NEAT)

> **Fight the evolved AI Boss live in your browser (no install required):**  
> **[Launch Interactive HTML5 Arena](https://mmohibali.github.io/adaptive-boss-neat/)**

A 2D top-down combat arena where an AI boss evolves **both its neural network topology and connection weights** using **NEAT (`neat-python`)**, trained headlessly in Python across multiple CPU cores with rotating seeds and exported to zero-dependency HTML5/JavaScript for live 60 FPS browser combat with a real-time neural topology HUD.

<!-- Drag and drop your recorded 15–20s .mp4 gameplay demo in GitHub's web editor right here -->

---

## Key Engineering Highlights

* **Decoupled Headless Physics Engine (`engine/`):** Fixed-timestep (60 Hz) 2D combat simulation written in pure Python stdlib—zero rendering dependencies—enabling parallel multi-core evolution over 100x faster than real-time.
* **Action-Aligned Tactical Sensors (`engine/arena.py`):** Extracts 16 normalized sensors including enemy unit direction/distance/velocity, Time-to-Collision (TTC) perpendicular escape vectors and urgency for the 2 most imminent bullets, wall position, cooldown readiness, and HP.
* **Multi-Archetype Curriculum & Difficulty Tiers (`engine/bots.py`):** Evaluates every genome across **6 mirrored-spawn matches per generation** against `RusherBot`, `SniperBot`, and `DodgerBot` (EMA-smoothed velocity tracking + TTC dodging), with **Easy / Normal / Hard** benchmark tiers built into both desktop and browser builds.
* **Rotating-Seed Training + Held-Out Validation (`ai/train.py`, `ai/fitness.py`):** Rotates bot RNG seeds every generation to prevent memorization, enforces 2D maneuvering with anti-axis-lock penalties, and selects the final champion across **18 completely unseen held-out matches**.
* **Real-Time Neural Topology HUD (`ai/network_inspector.py`, `ui/neural_hud.py`, `web/network.js`):** Renders all 16 inputs, organically evolved hidden neurons, and 5 actions firing live at 60 FPS (emerald = excitatory, crimson = inhibitory, gold ring = active firing).
* **Automated CI/CD Python → Browser Pipeline (`.github/workflows/deploy-pages.yml`):** Serializes the champion genome into topological evaluation order (`champion_genome.json`) with exact `neat-python` 2.0 activation parity, verified by **14 automated `unittest` cases** before auto-deploying to GitHub Pages.

---

## Evolution Telemetry & Out-of-Sample Benchmark

![NEAT Evolution Dashboard](analytics/evolution_dashboard.png)

Over **50 rotating-seed generations** (`pop_size=72`, 3 CPU workers), champion fitness rose from `117.63` (population mean `27.61`) to a `637.38` peak (final mean `187.70`), maintaining `5–12` active species while organically growing from `2` to **`9` active hidden nodes and `46` active connections** (pruned via `required_for_output` from the raw `12H / 50C` genome).

| Opponent Tier | Unseen Benchmark (18 Matches) | Win Rate | Blended Fitness | Archetype Breakdown |
| :--- | :---: | :---: | :---: | :--- |
| **Easy** | **18 – 0** | `100.0%` | `685.32` | Rusher `6/6` · Sniper `6/6` · Dodger `6/6` |
| **Normal** *(Training Tier)* | **18 – 0** | `100.0%` | `622.01` | Rusher `6/6` · Sniper `6/6` · Dodger `6/6` |
| **Hard** *(25 ms Multi-Bullet Ace)* | **7 – 11** | `38.9%` | `358.76` | Rusher `3/6` · Sniper `1/6` · Dodger `3/6` |

### Engineering Case Study: Debugging Emergent Exploits & Overfitting
Iterative playtesting uncovered three classic ML/game-AI failure modes that shaped the final architecture:
1. **Wall-Velocity Exploit:** Early generations parked against the right wall because position clamping left `vx/vy` non-zero, feeding phantom velocity to opposing bots' lead-aiming. **Fix:** Computed true post-clamp velocity (`vx = (x - prev_x) / dt`), verified by `test_wall_clamping_zeros_blocked_velocity`.
2. **Fixed-Seed Memorization:** Training on static seeds let a sparse 6-connection network score 100% in training while collapsing to ~20% on unseen browser rounds. **Fix:** Rotated RNG seeds every generation and added 18-match held-out validation selection.
3. **Single-Axis Lock:** Raw projectile deltas required non-linear cross-products to compute dodge vectors, causing feed-forward nets to shuffle on one axis. **Fix:** Engineered TTC perpendicular escape sensors (`test_sensors_detect_imminent_threat_and_ignore_passed_bullets`) and anti-axis-lock 2D travel scoring—lifting unseen Normal win rate from `~20%` to **`100%`** and Hard win rate to **`38.9%`**.

---

## Neural Architecture (16 Inputs → Evolved Hidden Layers → 5 Outputs)

| Layer | Dimensions | Details |
| :--- | :--- | :--- |
| **Inputs** | `16` normalized sensors | `Enemy DirX/Y`, `Enemy Dist`, `Enemy vX/vY`, `Dodge1/2 X/Y` + `Threat1/2 Urg`, `Wall X/Y`, `Dash Rdy`, `Spread Rdy`, `Boss HP` |
| **Hidden** | Evolved by NEAT | `9` active hidden neurons and `46` active connections (organically grown from `2` initial hidden nodes) |
| **Outputs** | `5` combat actions | `move_x`, `move_y`, primary `fire`, invulnerability `dash`, 5-way `spread` burst |

---

## Quick Start (Local Development)

```bash
# 1. Clone and activate virtual environment
git clone https://github.com/mmohibali/adaptive-boss-neat.git
cd adaptive-boss-neat
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the automated unit test suite (14 tests)
python -m unittest discover -s tests -v

# 3. Evolve a new boss with rotating seeds + 18-match validation, export JSON, and plot telemetry
python -m ai.train --generations 50
python -m ai.export_champion
python -m analytics.plot_evolution

# 4. Fight the evolved boss locally (Pygame desktop or HTML5 browser)
python -m ui.game
python -m http.server 8000 --directory web