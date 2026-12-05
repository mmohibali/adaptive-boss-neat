const CFG = {
  DT: 1 / 60,
  MAX_DURATION: 45.0,
  W: 800,
  H: 600,
  FIGHTER_RADIUS: 18,
  MAX_HP: 100,
  SPEED: 240,
  DASH_SPEED: 760,
  DASH_DURATION: 0.18,
  DASH_COOLDOWN: 2.0,
  FIRE_COOLDOWN: 0.32,
  PROJ_SPEED: 520,
  PROJ_RADIUS: 6,
  PROJ_DAMAGE: 10,
  SPREAD_COOLDOWN: 2.6,
  SPREAD_COUNT: 5,
  SPREAD_ARC: 0.70,
  SPREAD_SPEED: 430,
  SPREAD_DAMAGE: 7,
  GRAZE_MULT: 2.1,
};

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function createFighter(id, x, y, facing) {
  return {
    id,
    x,
    y,
    vx: 0,
    vy: 0,
    facing,
    radius: CFG.FIGHTER_RADIUS,
    hp: CFG.MAX_HP,
    maxHp: CFG.MAX_HP,
    fireCd: 0,
    spreadCd: 0,
    dashCd: 0,
    dashTimer: 0,
    dashDx: 0,
    dashDy: 0,
    stats: { damageDealt: 0, evasions: 0, dashesUsed: 0 },
  };
}

class WebCombatArena {
  constructor() {
    this.spawnIndex = 0;
    this.reset();
  }

  reset() {
    const presets = [
      [0.24, 0.50, 0.76, 0.50],
      [0.76, 0.50, 0.24, 0.50],
      [0.24, 0.28, 0.76, 0.72],
      [0.76, 0.28, 0.24, 0.72],
    ];
    const [pxf, pyf, bxf, byf] = presets[this.spawnIndex % presets.length];
    this.spawnIndex += 1;

    const px = CFG.W * pxf;
    const py = CFG.H * pyf;
    const bx = CFG.W * bxf;
    const by = CFG.H * byf;

    this.player = createFighter("player", px, py, Math.atan2(by - py, bx - px));
    this.boss = createFighter("boss", bx, by, Math.atan2(py - by, px - bx));
    this.aimEstVx = { player: 0, boss: 0 };
    this.aimEstVy = { player: 0, boss: 0 };
    this.projectiles = [];
    this.particles = [];
    this.afterimages = [];
    this.elapsed = 0;
    this.done = false;
    this.winner = null;
    this.shakeTimer = 0;
    this.shakeMag = 0;
  }

  spawnBurst(x, y, color, count, minSpd = 60, maxSpd = 220, life = 0.34) {
    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = minSpd + Math.random() * (maxSpd - minSpd);
      this.particles.push({
        x,
        y,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        color,
        radius: 2 + Math.random() * 2.5,
        life,
        maxLife: life,
      });
    }
  }

  getBossSensors() {
    const me = this.boss;
    const enemy = this.player;

    const dx = enemy.x - me.x;
    const dy = enemy.y - me.y;
    const dist = Math.max(1e-5, Math.hypot(dx, dy));
    const dirX = dx / dist;
    const dirY = dy / dist;
    const normDist = clamp(dist / 500.0, 0, 1) * 2 - 1;
    const evx = clamp(enemy.vx / CFG.SPEED, -1, 1);
    const evy = clamp(enemy.vy / CFG.SPEED, -1, 1);

    const maxTtc = 0.65;
    const cx = CFG.W * 0.5;
    const cy = CFG.H * 0.5;
    const threats = [];

    for (const p of this.projectiles) {
      if (p.ownerId === "boss") continue;
      const vSq = p.vx * p.vx + p.vy * p.vy;
      if (vSq < 1e-5) continue;

      const rx = me.x - p.x;
      const ry = me.y - p.y;
      const ttc = (rx * p.vx + ry * p.vy) / vSq;
      if (ttc <= 0 || ttc >= maxTtc) continue;

      const closeX = p.x + p.vx * ttc;
      const closeY = p.y + p.vy * ttc;
      const offX = me.x - closeX;
      const offY = me.y - closeY;
      const missDist = Math.hypot(offX, offY);
      if (missDist > me.radius + p.radius + 34.0) continue;

      let ex, ey;
      if (missDist > 4.0) {
        ex = offX / missDist;
        ey = offY / missDist;
      } else {
        const spd = Math.sqrt(vSq);
        const px1 = -p.vy / spd;
        const py1 = p.vx / spd;
        const px2 = p.vy / spd;
        const py2 = -p.vx / spd;
        const d1 = (me.x + px1 * 60 - cx) ** 2 + (me.y + py1 * 60 - cy) ** 2;
        const d2 = (me.x + px2 * 60 - cx) ** 2 + (me.y + py2 * 60 - cy) ** 2;
        [ex, ey] = d1 <= d2 ? [px1, py1] : [px2, py2];
      }

      const urg = clamp(1.0 - ttc / maxTtc, 0, 1);
      threats.push({ ttc, ex, ey, urg });
    }

    threats.sort((a, b) => a.ttc - b.ttc);
    const threatFeatures = [];
    for (let i = 0; i < 2; i++) {
      if (i < threats.length) {
        threatFeatures.push(threats[i].ex, threats[i].ey, threats[i].urg);
      } else {
        threatFeatures.push(0.0, 0.0, 0.0);
      }
    }

    const normX = (me.x / CFG.W) * 2 - 1;
    const normY = (me.y / CFG.H) * 2 - 1;
    const dashReady = clamp(1 - me.dashCd / CFG.DASH_COOLDOWN, 0, 1);
    const spreadReady = clamp(1 - me.spreadCd / CFG.SPREAD_COOLDOWN, 0, 1);
    const hpRatio = clamp(me.hp / me.maxHp, 0, 1);

    return [
      dirX,
      dirY,
      normDist,
      evx,
      evy,
      ...threatFeatures,
      normX,
      normY,
      dashReady,
      spreadReady,
      hpRatio,
    ];
  }

  _autoAimAngle(f, enemy) {
    let evx = enemy.vx;
    let evy = enemy.vy;
    const espd = Math.hypot(evx, evy);
    if (espd > CFG.SPEED) {
      const s = CFG.SPEED / espd;
      evx *= s;
      evy *= s;
    }
    const alpha = 0.16;
    this.aimEstVx[f.id] += alpha * (evx - this.aimEstVx[f.id]);
    this.aimEstVy[f.id] += alpha * (evy - this.aimEstVy[f.id]);

    const dist = Math.hypot(enemy.x - f.x, enemy.y - f.y);
    const t = Math.min(0.50, dist / CFG.PROJ_SPEED);
    const tx = clamp(enemy.x + this.aimEstVx[f.id] * t * 0.78, enemy.radius, CFG.W - enemy.radius);
    const ty = clamp(enemy.y + this.aimEstVy[f.id] * t * 0.78, enemy.radius, CFG.H - enemy.radius);
    return Math.atan2(ty - f.y, tx - f.x);
  }

  step(playerAct, bossAct) {
    if (this.done) return;
    const dt = CFG.DT;
    this.elapsed += dt;

    this._updateFighter(this.player, this.boss, playerAct, dt);
    this._updateFighter(this.boss, this.player, bossAct, dt);
    this._updateProjectiles(dt);
    this._checkEnd();
  }

  _updateFighter(f, enemy, act, dt) {
    if (f.hp <= 0) return;

    f.fireCd = Math.max(0, f.fireCd - dt);
    f.spreadCd = Math.max(0, f.spreadCd - dt);
    f.dashCd = Math.max(0, f.dashCd - dt);

    f.facing =
      act.aimAngle !== null && act.aimAngle !== undefined
        ? act.aimAngle
        : this._autoAimAngle(f, enemy);

    let mx = clamp(act.moveX, -1, 1);
    let my = clamp(act.moveY, -1, 1);
    const mag = Math.hypot(mx, my);
    if (mag > 1) {
      mx /= mag;
      my /= mag;
    }

    if (act.dash && f.dashCd <= 0 && f.dashTimer <= 0) {
      if (mag > 0.15) {
        f.dashDx = mx / mag;
        f.dashDy = my / mag;
      } else {
        const ang = f.facing + Math.PI * 0.5;
        f.dashDx = Math.cos(ang);
        f.dashDy = Math.sin(ang);
      }
      f.dashTimer = CFG.DASH_DURATION;
      f.dashCd = CFG.DASH_COOLDOWN;
      f.stats.dashesUsed += 1;
    }

    let desiredVx, desiredVy;
    if (f.dashTimer > 0) {
      desiredVx = f.dashDx * CFG.DASH_SPEED;
      desiredVy = f.dashDy * CFG.DASH_SPEED;
      f.dashTimer = Math.max(0, f.dashTimer - dt);
      this.afterimages.push({
        x: f.x,
        y: f.y,
        facing: f.facing,
        isBoss: f.id === "boss",
        life: 0.22,
        maxLife: 0.22,
      });
    } else {
      desiredVx = mx * CFG.SPEED;
      desiredVy = my * CFG.SPEED;
    }

    const prevX = f.x;
    const prevY = f.y;
    f.x = clamp(f.x + desiredVx * dt, f.radius, CFG.W - f.radius);
    f.y = clamp(f.y + desiredVy * dt, f.radius, CFG.H - f.radius);
    f.vx = (f.x - prevX) / dt;
    f.vy = (f.y - prevY) / dt;

    if (f.dashTimer <= 0) {
      if (act.spread && f.spreadCd <= 0) {
        this._fireSpread(f);
      } else if (act.fire && f.fireCd <= 0) {
        this._firePrimary(f);
      }
    }
  }

  _firePrimary(f) {
    const dist = f.radius + CFG.PROJ_RADIUS + 2;
    this.projectiles.push({
      ownerId: f.id,
      x: f.x + Math.cos(f.facing) * dist,
      y: f.y + Math.sin(f.facing) * dist,
      vx: Math.cos(f.facing) * CFG.PROJ_SPEED,
      vy: Math.sin(f.facing) * CFG.PROJ_SPEED,
      radius: CFG.PROJ_RADIUS,
      damage: CFG.PROJ_DAMAGE,
      isSpread: false,
      grazed: false,
    });
    f.fireCd = CFG.FIRE_COOLDOWN;
  }

  _fireSpread(f) {
    const half = CFG.SPREAD_ARC * 0.5;
    const step = CFG.SPREAD_ARC / (CFG.SPREAD_COUNT - 1);
    const dist = f.radius + CFG.PROJ_RADIUS + 2;
    for (let i = 0; i < CFG.SPREAD_COUNT; i++) {
      const ang = f.facing - half + i * step;
      this.projectiles.push({
        ownerId: f.id,
        x: f.x + Math.cos(ang) * dist,
        y: f.y + Math.sin(ang) * dist,
        vx: Math.cos(ang) * CFG.SPREAD_SPEED,
        vy: Math.sin(ang) * CFG.SPREAD_SPEED,
        radius: CFG.PROJ_RADIUS - 1,
        damage: CFG.SPREAD_DAMAGE,
        isSpread: true,
        grazed: false,
      });
    }
    f.spreadCd = CFG.SPREAD_COOLDOWN;
    f.fireCd = Math.max(f.fireCd, CFG.FIRE_COOLDOWN);
    this.spawnBurst(f.x, f.y, "#fb923c", 10, 60, 170, 0.24);
  }

  _updateProjectiles(dt) {
    const next = [];
    for (const p of this.projectiles) {
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      if (p.x < -20 || p.x > CFG.W + 20 || p.y < -20 || p.y > CFG.H + 20) continue;

      const target = p.ownerId === "player" ? this.boss : this.player;
      const attacker = p.ownerId === "player" ? this.player : this.boss;
      const dx = p.x - target.x;
      const dy = p.y - target.y;
      const distSq = dx * dx + dy * dy;
      const hitR = target.radius + p.radius;
      const grazeR = target.radius * CFG.GRAZE_MULT + p.radius;

      if (distSq <= hitR * hitR) {
        if (target.dashTimer > 0) {
          if (!p.grazed) {
            p.grazed = true;
            target.stats.evasions += 1;
            this.spawnBurst(target.x, target.y, "#facc15", 7, 45, 140, 0.22);
          }
          next.push(p);
        } else {
          const dmg = Math.min(target.hp, p.damage);
          target.hp = Math.max(0, target.hp - p.damage);
          attacker.stats.damageDealt += dmg;
          this.spawnBurst(
            p.x,
            p.y,
            target.id === "boss" ? "#fb7185" : "#38bdf8",
            12,
            60,
            220,
            0.3
          );
          this.shakeTimer = 0.14;
          this.shakeMag = 6;
          if (target.hp <= 0) {
            this.spawnBurst(target.x, target.y, "#ffffff", 36, 90, 340, 0.65);
            this.shakeTimer = 0.35;
            this.shakeMag = 12;
          }
        }
        continue;
      }

      if (!p.grazed && distSq <= grazeR * grazeR) {
        p.grazed = true;
        target.stats.evasions += 1;
        this.spawnBurst(p.x, p.y, "#facc15", 5, 40, 120, 0.2);
      }
      next.push(p);
    }
    this.projectiles = next;
  }

  _checkEnd() {
    if (this.player.hp <= 0 && this.boss.hp <= 0) {
      this.done = true;
      this.winner = "draw";
    } else if (this.player.hp <= 0) {
      this.done = true;
      this.winner = "boss";
    } else if (this.boss.hp <= 0) {
      this.done = true;
      this.winner = "player";
    } else if (this.elapsed >= CFG.MAX_DURATION) {
      this.done = true;
      this.winner =
        this.boss.hp > this.player.hp
          ? "boss"
          : this.player.hp > this.boss.hp
          ? "player"
          : "draw";
    }
  }

  updateFx(dt) {
    this.particles = this.particles.filter((p) => {
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.vx *= 0.94;
      p.vy *= 0.94;
      p.life -= dt;
      return p.life > 0;
    });
    this.afterimages = this.afterimages.filter((a) => {
      a.life -= dt;
      return a.life > 0;
    });
    this.shakeTimer = Math.max(0, this.shakeTimer - dt);
  }
}

// --- Rendering Helpers ---

function drawShip(ctx, x, y, angle, isBoss, alpha = 1.0) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.translate(x, y);
  ctx.rotate(angle);

  ctx.fillStyle = isBoss ? "rgba(225, 29, 72, 0.18)" : "rgba(34, 184, 207, 0.18)";
  ctx.beginPath();
  ctx.arc(0, 0, 22, 0, Math.PI * 2);
  ctx.fill();

  if (isBoss) {
    ctx.fillStyle = "#e11d48";
    ctx.strokeStyle = "#fda4af";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(19, 0);
    ctx.lineTo(2, -16);
    ctx.lineTo(-14, -12);
    ctx.lineTo(-18, 0);
    ctx.lineTo(-14, 12);
    ctx.lineTo(2, 16);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#fda4af";
    ctx.fillRect(6, -11, 12, 4);
    ctx.fillRect(6, 7, 12, 4);

    ctx.fillStyle = "#fff0b4";
    ctx.beginPath();
    ctx.arc(-2, 0, 5.5, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.fillStyle = "#22b8cf";
    ctx.strokeStyle = "#a5f3fc";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(19, 0);
    ctx.lineTo(-11, -14);
    ctx.lineTo(-6, 0);
    ctx.lineTo(-11, 14);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#e0faff";
    ctx.beginPath();
    ctx.arc(0, 0, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

function drawArena(ctx, arena, mode, difficulty) {
  ctx.save();

  if (arena.shakeTimer > 0) {
    const m = arena.shakeMag * (arena.shakeTimer / 0.25);
    ctx.translate((Math.random() * 2 - 1) * m, (Math.random() * 2 - 1) * m);
  }

  ctx.fillStyle = "#0b0f19";
  ctx.fillRect(0, 0, CFG.W, CFG.H);

  ctx.strokeStyle = "#161e30";
  ctx.lineWidth = 1;
  for (let x = 0; x <= CFG.W; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, CFG.H);
    ctx.stroke();
  }
  for (let y = 0; y <= CFG.H; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(CFG.W, y);
    ctx.stroke();
  }

  for (const a of arena.afterimages) {
    drawShip(ctx, a.x, a.y, a.facing, a.isBoss, 0.45 * (a.life / a.maxLife));
  }

  for (const p of arena.projectiles) {
    const glow =
      p.ownerId === "player" ? "#38bdf8" : p.isSpread ? "#fb923c" : "#f43f5e";
    const core = p.ownerId === "player" ? "#e0faff" : "#fff1f2";
    ctx.fillStyle = glow + "44";
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.radius * 2, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.radius + 1, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = core;
    ctx.beginPath();
    ctx.arc(p.x, p.y, Math.max(2, p.radius - 2), 0, Math.PI * 2);
    ctx.fill();
  }

  for (const f of [arena.player, arena.boss]) {
    if (f.hp <= 0) continue;
    if (f.dashTimer > 0) {
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(f.x, f.y, f.radius + 7, 0, Math.PI * 2);
      ctx.stroke();
    }
    drawShip(ctx, f.x, f.y, f.facing, f.id === "boss", 1.0);

    const bw = 34;
    const ready = clamp(1 - f.dashCd / CFG.DASH_COOLDOWN, 0, 1);
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(f.x - bw / 2, f.y + f.radius + 8, bw, 4);
    ctx.fillStyle = ready >= 0.99 ? "#facc15" : "#64748b";
    ctx.fillRect(f.x - bw / 2, f.y + f.radius + 8, bw * ready, 4);
  }

  for (const p of arena.particles) {
    const ratio = Math.max(0, p.life / p.maxLife);
    ctx.fillStyle = p.color;
    ctx.globalAlpha = ratio;
    ctx.beginPath();
    ctx.arc(p.x, p.y, Math.max(1, p.radius * ratio), 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  const pRatio = arena.player.hp / arena.player.maxHp;
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(18, 16, 260, 16);
  ctx.fillStyle = "#22d3ee";
  ctx.fillRect(18, 16, 260 * pRatio, 16);
  ctx.font = "bold 12px Consolas, monospace";
  ctx.fillStyle = "#f0f9ff";
  ctx.textAlign = "left";
  const leftLabel =
    mode === "human" ? "HUMAN" : `${mode.toUpperCase()} (${difficulty.toUpperCase()})`;
  ctx.fillText(`${leftLabel}  ${Math.round(arena.player.hp)}`, 24, 28);

  const bRatio = arena.boss.hp / arena.boss.maxHp;
  const bx = CFG.W - 278;
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(bx, 16, 260, 16);
  ctx.fillStyle = "#f43f5e";
  ctx.fillRect(bx + 260 * (1 - bRatio), 16, 260 * bRatio, 16);
  ctx.fillStyle = "#fff1f2";
  ctx.textAlign = "right";
  ctx.fillText(`NEAT BOSS  ${Math.round(arena.boss.hp)}`, bx + 254, 28);

  const rem = Math.max(0, CFG.MAX_DURATION - arena.elapsed);
  ctx.fillStyle = "#e2e8f0";
  ctx.textAlign = "center";
  ctx.fillText(`${rem.toFixed(1)}s`, CFG.W / 2, 28);

  if (arena.done) {
    ctx.fillStyle = "rgba(8, 10, 18, 0.65)";
    ctx.fillRect(0, 0, CFG.W, CFG.H);

    let msg = "DRAW";
    let col = "#facc15";
    if (arena.winner === "boss") {
      msg = "NEAT BOSS WINS";
      col = "#f43f5e";
    } else if (arena.winner === "player") {
      msg = mode === "human" ? "YOU DEFEATED THE BOSS!" : `${mode.toUpperCase()} BOT WINS!`;
      col = "#22d3ee";
    }

    ctx.font = "bold 36px Consolas, monospace";
    ctx.fillStyle = col;
    ctx.fillText(msg, CFG.W / 2, CFG.H / 2 - 14);

    ctx.font = "15px Consolas, monospace";
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText("Press [R] or click Rematch to fight again", CFG.W / 2, CFG.H / 2 + 24);
  }

  ctx.restore();
}

// --- Application Bootstrap ---

async function initApp() {
  const arenaCanvas = document.getElementById("arenaCanvas");
  const hudCanvas = document.getElementById("hudCanvas");
  const arenaCtx = arenaCanvas.getContext("2d");

  const res = await fetch("./champion_genome.json");
  if (!res.ok) {
    throw new Error("Could not load champion_genome.json. Serve this folder over HTTP.");
  }
  const genomeData = await res.json();
  const network = new BrowserNeatNetwork(genomeData);
  const hud = new LiveTopologyHUD(hudCanvas, network);
  const arena = new WebCombatArena();

  const meta = genomeData.metadata;
  document.getElementById("metaFitness").textContent = meta.fitness.toFixed(1);
  document.getElementById("metaGens").textContent = `${meta.generations_trained} gens`;
  document.getElementById("metaTopo").textContent = `${meta.num_hidden}H / ${meta.num_connections}C`;

  let mode = "human";
  let difficulty = "normal";
  let bot = null;
  let paused = false;
  let recordedMatchEnd = false;
  let humanWins = 0;
  let bossWins = 0;

  const diffGroup = document.getElementById("difficultyGroup");

  const keys = new Set();
  const mouse = { x: CFG.W * 0.7, y: CFG.H * 0.5, left: false, right: false };

  window.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if ([" ", "arrowup", "arrowdown", "arrowleft", "arrowright"].includes(k)) {
      e.preventDefault();
    }
    if (k === "r") {
      resetMatch();
      return;
    }
    keys.add(k);
  });

  window.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));

  arenaCanvas.addEventListener("mousemove", (e) => {
    const rect = arenaCanvas.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * CFG.W;
    mouse.y = ((e.clientY - rect.top) / rect.height) * CFG.H;
  });

  arenaCanvas.addEventListener("mousedown", (e) => {
    if (e.button === 0) mouse.left = true;
    if (e.button === 2) mouse.right = true;
  });

  window.addEventListener("mouseup", (e) => {
    if (e.button === 0) mouse.left = false;
    if (e.button === 2) mouse.right = false;
  });

  arenaCanvas.addEventListener("contextmenu", (e) => e.preventDefault());

  function resetMatch() {
    arena.reset();
    if (bot) bot.reset();
    recordedMatchEnd = false;
    paused = false;
    document.getElementById("btnPause").textContent = "Pause";
  }

  function setMode(nextMode) {
    mode = nextMode;
    bot = mode === "human" ? null : new BrowserBot(mode, difficulty);
    document.querySelectorAll("[data-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    });
    diffGroup.classList.toggle("dimmed", mode === "human");
    resetMatch();
  }

  function setDifficulty(nextDiff) {
    difficulty = nextDiff;
    document.querySelectorAll("[data-diff]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.diff === difficulty);
    });
    if (mode !== "human") {
      bot = new BrowserBot(mode, difficulty);
      resetMatch();
    }
  }

  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  document.querySelectorAll("[data-diff]").forEach((btn) => {
    btn.addEventListener("click", () => setDifficulty(btn.dataset.diff));
  });

  document.getElementById("btnReset").addEventListener("click", resetMatch);
  document.getElementById("btnPause").addEventListener("click", (e) => {
    paused = !paused;
    e.target.textContent = paused ? "Resume" : "Pause";
  });

  function readHumanAction() {
    const mx =
      (keys.has("d") || keys.has("arrowright") ? 1 : 0) -
      (keys.has("a") || keys.has("arrowleft") ? 1 : 0);
    const my =
      (keys.has("s") || keys.has("arrowdown") ? 1 : 0) -
      (keys.has("w") || keys.has("arrowup") ? 1 : 0);
    const aim = Math.atan2(mouse.y - arena.player.y, mouse.x - arena.player.x);
    return {
      moveX: mx,
      moveY: my,
      fire: mouse.left,
      dash: keys.has(" "),
      spread: mouse.right || keys.has("e"),
      aimAngle: aim,
    };
  }

  let lastTime = performance.now();
  let accumulator = 0;

  function frame(now) {
    const frameDt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;

    if (!paused) {
      accumulator += frameDt;
      while (accumulator >= CFG.DT) {
        if (!arena.done) {
          const sensors = arena.getBossSensors();
          const out = network.activate(sensors);
          const bossAction = {
            moveX: out[0],
            moveY: out[1],
            fire: out[2] > 0.2,
            dash: out[3] > 0.5,
            spread: out[4] > 0.5,
            aimAngle: null,
          };
          const playerAction = bot ? bot.decide(arena) : readHumanAction();
          arena.step(playerAction, bossAction);
        } else if (!recordedMatchEnd) {
          recordedMatchEnd = true;
          if (mode === "human") {
            if (arena.winner === "player") humanWins += 1;
            else if (arena.winner === "boss") bossWins += 1;
            document.getElementById("sessionScore").textContent = `${humanWins}W - ${bossWins}L`;
          }
        }
        arena.updateFx(CFG.DT);
        accumulator -= CFG.DT;
      }
    }

    drawArena(arenaCtx, arena, mode, difficulty);
    const modeLabel =
      mode === "human"
        ? "Human vs NEAT Boss"
        : `${mode[0].toUpperCase() + mode.slice(1)}Bot [${difficulty.toUpperCase()}] vs Boss`;
    hud.draw(arena, modeLabel);

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

initApp().catch((err) => {
  console.error(err);
  alert(err.message);
});