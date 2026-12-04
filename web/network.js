class BrowserNeatNetwork {
  constructor(genomeData) {
    this.metadata = genomeData.metadata;
    this.inputIds = genomeData.input_ids.map(String);
    this.outputIds = genomeData.output_ids.map(String);
    this.layerMap = genomeData.layer_map;
    this.evalNodes = genomeData.eval_nodes.map((n) => ({
      id: String(n.id),
      bias: n.bias,
      response: n.response,
      activation: n.activation,
      incoming: n.incoming.map(([src, w]) => [String(src), w]),
    }));
    this.connections = genomeData.connections.map((c) => ({
      from: String(c.from),
      to: String(c.to),
      weight: c.weight,
    }));

    this.nodeValues = {};
    for (const id of Object.keys(this.layerMap)) {
      this.nodeValues[id] = 0.0;
    }
  }

  static applyActivation(name, z) {
    if (name === "tanh") {
      const clamped = Math.max(-60, Math.min(60, 2.5 * z));
      return Math.tanh(clamped);
    }
    if (name === "sigmoid") {
      const clamped = Math.max(-60, Math.min(60, 5.0 * z));
      return 1.0 / (1.0 + Math.exp(-clamped));
    }
    if (name === "relu") {
      return z > 0 ? z : 0;
    }
    return Math.tanh(Math.max(-60, Math.min(60, 2.5 * z)));
  }

  activate(inputs) {
    for (let i = 0; i < this.inputIds.length; i++) {
      this.nodeValues[this.inputIds[i]] = inputs[i];
    }

    for (const node of this.evalNodes) {
      let sum = 0.0;
      for (const [src, weight] of node.incoming) {
        sum += (this.nodeValues[src] || 0.0) * weight;
      }
      const z = node.bias + node.response * sum;
      this.nodeValues[node.id] = BrowserNeatNetwork.applyActivation(node.activation, z);
    }

    return this.outputIds.map((oid) => this.nodeValues[oid] || 0.0);
  }
}

class LiveTopologyHUD {
  constructor(canvas, network) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.network = network;
    this.nodePositions = this._computeLayout();
  }

  _computeLayout() {
    const w = this.canvas.width;
    const h = this.canvas.height;
    const graphTop = 86;
    const graphBottom = h - 114;
    const graphLeft = 86;
    const graphRight = w - 74;

    const layers = {};
    let maxLayer = 0;
    for (const [nid, layerIdx] of Object.entries(this.network.layerMap)) {
      if (!layers[layerIdx]) layers[layerIdx] = [];
      layers[layerIdx].push(nid);
      if (layerIdx > maxLayer) maxLayer = layerIdx;
    }

    // Keep sensors and outputs in exact semantic order
    layers[0] = [...this.network.inputIds];
    layers[maxLayer] = [...this.network.outputIds];
    for (const key of Object.keys(layers)) {
      const idx = Number(key);
      if (idx !== 0 && idx !== maxLayer) {
        layers[idx].sort((a, b) => Number(a) - Number(b));
      }
    }

    const positions = {};
    const numLayers = Math.max(2, maxLayer + 1);
    for (const [layerKey, nids] of Object.entries(layers)) {
      const layerIdx = Number(layerKey);
      const x = graphLeft + (layerIdx / (numLayers - 1)) * (graphRight - graphLeft);
      const count = nids.length;
      nids.forEach((nid, i) => {
        const y =
          count === 1
            ? (graphTop + graphBottom) * 0.5
            : graphTop + (i / (count - 1)) * (graphBottom - graphTop);
        positions[nid] = { x, y };
      });
    }
    return positions;
  }

  draw(arena, modeLabel) {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const meta = this.network.metadata;

    ctx.fillStyle = "#0e121c";
    ctx.fillRect(0, 0, w, h);

    // Header
    ctx.font = "bold 15px Consolas, monospace";
    ctx.fillStyle = "#e2e8f0";
    ctx.textAlign = "left";
    ctx.fillText("NEAT BOSS BRAIN (LIVE TOPOLOGY)", 16, 26);

    ctx.font = "12px Consolas, monospace";
    ctx.fillStyle = "#facc15";
    ctx.fillText(
      `Nodes: ${meta.num_inputs} in | ${meta.num_hidden} hidden | ${meta.num_outputs} out   Conns: ${meta.num_connections}`,
      16,
      46
    );

    ctx.font = "11px Consolas, monospace";
    ctx.fillStyle = "#8a98b2";
    ctx.fillText(`Mode: ${modeLabel}`, 16, 64);

    // 1. Draw live weighted connections
    for (const conn of this.network.connections) {
      const p1 = this.nodePositions[conn.from];
      const p2 = this.nodePositions[conn.to];
      if (!p1 || !p2) continue;

      const srcVal = this.network.nodeValues[conn.from] || 0;
      const signal = Math.abs(srcVal * conn.weight);
      const alpha = Math.min(0.92, 0.14 + signal * 0.45);
      const rgb = conn.weight >= 0 ? "34, 211, 153" : "244, 63, 94";

      ctx.strokeStyle = `rgba(${rgb}, ${alpha.toFixed(2)})`;
      ctx.lineWidth = signal < 0.7 ? 1 : signal < 1.8 ? 2 : 3;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    }

    // 2. Draw neurons
    const outThresholds = {
      [this.network.outputIds[2]]: 0.2,
      [this.network.outputIds[3]]: 0.5,
      [this.network.outputIds[4]]: 0.5,
    };
    const inputSet = new Set(this.network.inputIds);
    const outputSet = new Set(this.network.outputIds);

    for (const [nid, pos] of Object.entries(this.nodePositions)) {
      const val = this.network.nodeValues[nid] || 0;
      const clamped = Math.max(-1, Math.min(1, val));
      const isHidden = !inputSet.has(nid) && !outputSet.has(nid);
      const radius = isHidden ? 9 : 7;

      let fill;
      if (clamped >= 0) {
        const r = Math.round(35 + 20 * clamped);
        const g = Math.round(45 + 195 * clamped);
        const b = Math.round(65 + 135 * clamped);
        fill = `rgb(${r},${g},${b})`;
      } else {
        const m = -clamped;
        const r = Math.round(35 + 210 * m);
        const g = Math.round(45 + 20 * m);
        const b = Math.round(65 + 30 * m);
        fill = `rgb(${r},${g},${b})`;
      }

      const isActiveOutput = nid in outThresholds && val > outThresholds[nid];
      if ((isHidden && Math.abs(clamped) > 0.35) || isActiveOutput) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, radius + 3, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#c8d7eb";
      ctx.lineWidth = 1;
      ctx.stroke();

      if (isHidden) {
        ctx.font = "10px Consolas, monospace";
        ctx.fillStyle = "#facc15";
        ctx.textAlign = "center";
        ctx.fillText(`H${nid}`, pos.x, pos.y - radius - 5);
      }
    }

    // Input labels
    ctx.font = "11px Consolas, monospace";
    ctx.textAlign = "right";
    ctx.fillStyle = "#94a3b8";
    this.network.inputIds.forEach((nid, i) => {
      const pos = this.nodePositions[nid];
      if (pos) ctx.fillText(meta.sensor_labels[i] || `In ${i}`, pos.x - 12, pos.y + 4);
    });

    // Output labels
    ctx.textAlign = "left";
    this.network.outputIds.forEach((nid, i) => {
      const pos = this.nodePositions[nid];
      if (!pos) return;
      const val = this.network.nodeValues[nid] || 0;
      const active = nid in outThresholds && val > outThresholds[nid];
      ctx.fillStyle = active ? "#facc15" : "#e2e8f0";
      ctx.fillText(meta.output_labels[i] || `Out ${i}`, pos.x + 12, pos.y + 4);
    });

    // 3. Bottom Combat Telemetry Card
    const boxX = 14;
    const boxY = h - 94;
    const boxW = w - 28;
    const boxH = 80;
    ctx.fillStyle = "#161c2a";
    ctx.strokeStyle = "#2d3a52";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(boxX, boxY, boxW, boxH, 6);
    ctx.fill();
    ctx.stroke();

    const s = arena.boss.stats;
    ctx.textAlign = "left";
    ctx.font = "12px Consolas, monospace";
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText(
      `Boss HP: ${arena.boss.hp.toFixed(1).padStart(5)}  |  Challenger HP: ${arena.player.hp.toFixed(1).padStart(5)}`,
      boxX + 12,
      boxY + 24
    );
    ctx.fillText(
      `Boss Dmg: ${s.damageDealt.toFixed(1).padStart(5)} |  Evasions: ${String(s.evasions).padStart(2)}  |  Dashes: ${s.dashesUsed}`,
      boxX + 12,
      boxY + 46
    );
    ctx.font = "11px Consolas, monospace";
    ctx.fillStyle = "#8a98b2";
    ctx.fillText(
      "Green = Excitatory (+)   Red = Inhibitory (-)   Gold Ring = Firing",
      boxX + 12,
      boxY + 67
    );
  }
}