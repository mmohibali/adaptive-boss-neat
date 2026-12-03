import pygame
from ai.network_inspector import InspectableNetwork, OUTPUT_LABELS, SENSOR_LABELS
from engine.arena import CombatArena


BG_PANEL = (14, 18, 28)
BORDER_COLOR = (45, 58, 82)
TEXT_MAIN = (226, 232, 240)
TEXT_MUTED = (138, 152, 178)
POS_WEIGHT = (34, 211, 153)   # Emerald green for excitatory weights
NEG_WEIGHT = (244, 63, 94)    # Crimson for inhibitory weights
ACCENT_GOLD = (250, 204, 21)


class NeuralTopologyHUD:
    """Draws the boss's live NEAT topology, firing weights, and combat telemetry."""

    def __init__(self, rect: pygame.Rect, network: InspectableNetwork) -> None:
        self.rect = rect
        self.network = network
        self.font_title = pygame.font.SysFont("consolas", 16, bold=True)
        self.font_label = pygame.font.SysFont("consolas", 11)
        self.font_stat = pygame.font.SysFont("consolas", 12)
        self.node_positions = self._compute_layout()

    def _compute_layout(self) -> dict[int, tuple[int, int]]:
        """Map every active neuron to (x, y) coordinates inside the HUD graph area."""
        graph_top = self.rect.top + 88
        graph_bottom = self.rect.bottom - 120
        graph_left = self.rect.left + 84
        graph_right = self.rect.right - 74

        layers: dict[int, list[int]] = {}
        for nid, layer_idx in self.network.layer_map.items():
            layers.setdefault(layer_idx, []).append(nid)

        # Preserve exact sensor/output ordering while sorting hidden nodes deterministically
        layers[0] = list(self.network.input_ids)
        max_layer = max(layers.keys())
        layers[max_layer] = list(self.network.output_ids)
        for idx in layers:
            if idx not in (0, max_layer):
                layers[idx].sort()

        positions: dict[int, tuple[int, int]] = {}
        num_layers = max(2, max_layer + 1)

        for layer_idx, nids in layers.items():
            x_ratio = layer_idx / (num_layers - 1)
            x = int(graph_left + x_ratio * (graph_right - graph_left))
            count = len(nids)
            for i, nid in enumerate(nids):
                if count == 1:
                    y = (graph_top + graph_bottom) // 2
                else:
                    y_ratio = i / (count - 1)
                    y = int(graph_top + y_ratio * (graph_bottom - graph_top))
                positions[nid] = (x, y)

        return positions

    def draw(
        self,
        surface: pygame.Surface,
        arena: CombatArena,
        mode_label: str,
    ) -> None:
        # Panel background + divider border
        pygame.draw.rect(surface, BG_PANEL, self.rect)
        pygame.draw.line(
            surface,
            BORDER_COLOR,
            (self.rect.left, self.rect.top),
            (self.rect.left, self.rect.bottom),
            2,
        )

        # Header
        title = self.font_title.render("NEAT BOSS BRAIN (LIVE TOPOLOGY)", True, TEXT_MAIN)
        surface.blit(title, (self.rect.left + 16, self.rect.top + 14))

        topo_text = (
            f"Nodes: 16 in | {self.network.num_hidden} hidden | 5 out   "
            f"Conns: {len(self.network.connections)}"
        )
        surface.blit(
            self.font_stat.render(topo_text, True, ACCENT_GOLD),
            (self.rect.left + 16, self.rect.top + 38),
        )
        surface.blit(
            self.font_label.render(f"Mode: {mode_label}", True, TEXT_MUTED),
            (self.rect.left + 16, self.rect.top + 56),
        )

        # 1. Draw weighted connections (modulated by real-time signal strength)
        edge_layer = pygame.Surface((self.rect.width, self.rect.height), pygame.SRCALPHA)
        ox, oy = self.rect.left, self.rect.top

        for src, dst, weight in self.network.connections:
            if src not in self.node_positions or dst not in self.node_positions:
                continue
            p1 = self.node_positions[src]
            p2 = self.node_positions[dst]
            src_val = self.network.node_values.get(src, 0.0)
            signal = abs(src_val * weight)

            base_col = POS_WEIGHT if weight >= 0 else NEG_WEIGHT
            alpha = int(min(235, 30 + signal * 120))
            thickness = 1 if signal < 0.7 else (2 if signal < 1.8 else 3)

            pygame.draw.line(
                edge_layer,
                (*base_col, alpha),
                (p1[0] - ox, p1[1] - oy),
                (p2[0] - ox, p2[1] - oy),
                thickness,
            )
        surface.blit(edge_layer, (ox, oy))

        # 2. Draw neurons + labels
        output_thresholds = {
            self.network.output_ids[2]: 0.2,
            self.network.output_ids[3]: 0.5,
            self.network.output_ids[4]: 0.5,
        }

        for nid, (x, y) in self.node_positions.items():
            val = self.network.node_values.get(nid, 0.0)
            clamped = max(-1.0, min(1.0, val))

            # Color maps negative -> crimson, neutral -> slate, positive -> cyan/emerald
            if clamped >= 0:
                fill = (
                    int(35 + 20 * clamped),
                    int(45 + 195 * clamped),
                    int(65 + 135 * clamped),
                )
            else:
                mag = -clamped
                fill = (
                    int(35 + 210 * mag),
                    int(45 + 20 * mag),
                    int(65 + 30 * mag),
                )

            is_hidden = nid not in self.network.input_ids and nid not in self.network.output_ids
            radius = 9 if is_hidden else 7

            # Highlight firing hidden nodes or active trigger outputs
            if is_hidden and abs(clamped) > 0.35:
                pygame.draw.circle(surface, ACCENT_GOLD, (x, y), radius + 3, 2)
            elif nid in output_thresholds and val > output_thresholds[nid]:
                pygame.draw.circle(surface, ACCENT_GOLD, (x, y), radius + 3, 2)

            pygame.draw.circle(surface, fill, (x, y), radius)
            pygame.draw.circle(surface, (200, 215, 235), (x, y), radius, 1)

            if is_hidden:
                lbl = self.font_label.render(f"H{nid}", True, ACCENT_GOLD)
                surface.blit(lbl, (x - lbl.get_width() // 2, y - radius - 14))

        # Input sensor labels (left)
        for idx, nid in enumerate(self.network.input_ids):
            x, y = self.node_positions[nid]
            text = self.font_label.render(SENSOR_LABELS[idx], True, TEXT_MUTED)
            surface.blit(text, (x - text.get_width() - 12, y - 6))

        # Output action labels (right)
        for idx, nid in enumerate(self.network.output_ids):
            x, y = self.node_positions[nid]
            val = self.network.node_values.get(nid, 0.0)
            active = (nid in output_thresholds and val > output_thresholds[nid])
            col = ACCENT_GOLD if active else TEXT_MAIN
            text = self.font_label.render(OUTPUT_LABELS[idx], True, col)
            surface.blit(text, (x + 12, y - 6))

        # 3. Bottom Combat Telemetry Box
        box = pygame.Rect(self.rect.left + 14, self.rect.bottom - 102, self.rect.width - 28, 88)
        pygame.draw.rect(surface, (22, 28, 42), box, border_radius=6)
        pygame.draw.rect(surface, BORDER_COLOR, box, 1, border_radius=6)

        stats = arena.boss.stats
        lines = [
            f"Boss HP: {arena.boss.hp:5.1f}   |   Challenger HP: {arena.player.hp:5.1f}",
            f"Boss Dmg: {stats.damage_dealt:5.1f}  |   Evasions: {stats.evasions:2d}   |   Dashes: {stats.dashes_used:2d}",
            "Controls: WASD Move | Mouse Aim | LMB Fire | RMB Spread | Space Dash",
            "Modes: [H] Human   [1] Rusher   [2] Sniper   [3] Dodger   [R] Reset",
        ]
        for i, line in enumerate(lines):
            col = TEXT_MAIN if i < 2 else TEXT_MUTED
            font = self.font_stat if i < 2 else self.font_label
            surface.blit(font.render(line, True, col), (box.left + 10, box.top + 8 + i * 19))