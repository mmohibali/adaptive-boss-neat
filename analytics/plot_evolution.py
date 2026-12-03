"""
Usage:
    python -m analytics.plot_evolution
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Headless backend for reliable PNG export
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = PROJECT_ROOT / "models" / "training_history.json"
OUTPUT_PNG = PROJECT_ROOT / "analytics" / "evolution_dashboard.png"


def plot_evolution_dashboard(
    history_path: Path = HISTORY_PATH,
    output_path: Path = OUTPUT_PNG,
) -> Path:
    """Plot fitness progression, species diversity, and topology complexity."""
    if not history_path.exists():
        raise FileNotFoundError(f"Training history not found at {history_path}")

    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    gens = [h["generation"] for h in history]
    best_fit = [h["best_fitness"] for h in history]
    mean_fit = [h["mean_fitness"] for h in history]
    species = [h["species_count"] for h in history]
    hidden = [h["best_hidden_nodes"] for h in history]
    conns = [h["best_enabled_connections"] for h in history]

    bg_fig = "#0b0f19"
    bg_ax = "#111827"
    grid_col = "#1f2937"
    text_col = "#e2e8f0"
    muted_col = "#94a3b8"

    plt.rcParams.update({
        "axes.edgecolor": "#334155",
        "axes.labelcolor": text_col,
        "xtick.color": muted_col,
        "ytick.color": muted_col,
        "text.color": text_col,
        "font.family": "DejaVu Sans",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=180, facecolor=bg_fig)
    fig.suptitle(
        "Adaptive Boss Arena — NEAT Neuroevolution Telemetry",
        fontsize=15,
        fontweight="bold",
        color="#f8fafc",
        y=0.98,
    )

    # Panel 1: Fitness Progression
    ax1 = axes[0]
    ax1.set_facecolor(bg_ax)
    ax1.plot(gens, best_fit, color="#22d399", linewidth=2.4, label="Champion Fitness")
    ax1.plot(gens, mean_fit, color="#38bdf8", linewidth=1.8, linestyle="--", label="Population Mean")
    ax1.fill_between(gens, mean_fit, best_fit, color="#22d399", alpha=0.12)
    ax1.set_title("Fitness Progression (3-Archetype Avg)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Composite Fitness")
    ax1.grid(True, color=grid_col, linestyle=":", linewidth=0.9)
    ax1.legend(facecolor=bg_ax, edgecolor="#334155", fontsize=9)

    # Panel 2: Species Diversity
    ax2 = axes[1]
    ax2.set_facecolor(bg_ax)
    ax2.bar(gens, species, color="#f43f5e", alpha=0.82, width=0.72)
    ax2.set_title("Speciation Diversity", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Active Species")
    ax2.yaxis.get_major_locator().set_params(integer=True)
    ax2.grid(True, axis="y", color=grid_col, linestyle=":", linewidth=0.9)

    # Panel 3: Champion Topology Complexity (Dual Axis)
    ax3 = axes[2]
    ax3.set_facecolor(bg_ax)
    line1 = ax3.plot(gens, hidden, color="#facc15", linewidth=2.4, marker="o", markersize=3.5, label="Hidden Nodes")
    ax3.set_title("Champion Topology Complexity", fontsize=11, fontweight="bold", pad=10)
    ax3.set_xlabel("Generation")
    ax3.set_ylabel("Hidden Nodes", color="#facc15")
    ax3.tick_params(axis="y", colors="#facc15")
    ax3.yaxis.get_major_locator().set_params(integer=True)
    ax3.grid(True, color=grid_col, linestyle=":", linewidth=0.9)

    ax3_r = ax3.twinx()
    line2 = ax3_r.plot(gens, conns, color="#a78bfa", linewidth=2.0, linestyle="--", label="Enabled Connections")
    ax3_r.set_ylabel("Enabled Connections", color="#a78bfa")
    ax3_r.tick_params(axis="y", colors="#a78bfa")
    ax3_r.spines["right"].set_color("#334155")

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, facecolor=bg_ax, edgecolor="#334155", fontsize=9, loc="upper left")

    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=bg_fig)
    plt.close(fig)

    print(f"Saved evolution analytics dashboard -> {output_path}")
    return output_path


if __name__ == "__main__":
    plot_evolution_dashboard()