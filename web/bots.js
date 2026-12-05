const DIFFICULTY_PROFILES = {
  easy: {
    decisionInterval: 0.18,
    ttcScale: 0.56,
    dodgeWeight: 0.42,
    moveBlend: 0.55,
    leadMult: 0.38,
    aimJitter: 0.14,
    dashChance: 0.28,
    dashTtc: 0.13,
    speedMult: 0.80,
    fireChance: 0.62,
    padBonus: 0.0,
    emaAlpha: 0.12,
    spreadRangeBonus: 0.0,
  },
  normal: {
    decisionInterval: 0.055,
    ttcScale: 0.95,
    dodgeWeight: 1.30,
    moveBlend: 0.32,
    leadMult: 0.90,
    aimJitter: 0.025,
    dashChance: 0.90,
    dashTtc: 0.15,
    speedMult: 1.00,
    fireChance: 0.95,
    padBonus: 2.5,
    emaAlpha: 0.16,
    spreadRangeBonus: 15.0,
  },
  hard: {
    decisionInterval: 0.025,
    ttcScale: 1.05,
    dodgeWeight: 1.85,
    moveBlend: 0.12,
    leadMult: 1.00,
    aimJitter: 0.0,
    dashChance: 1.00,
    dashTtc: 0.11,
    speedMult: 1.00,
    fireChance: 1.00,
    padBonus: 2.0,
    emaAlpha: 0.16,
    spreadRangeBonus: 0.0,
  },
};

function clampVal(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function normalizeVec(mx, my) {
  const m = Math.hypot(mx, my);
  return m < 1e-5 ? [0, 0] : [mx / m, my / m];
}

function wallAvoidance(me, margin = 95) {
  let wx = 0;
  let wy = 0;
  if (me.x < margin) wx += ((margin - me.x) / margin) ** 1.2;
  else if (me.x > CFG.W - margin) wx -= ((me.x - (CFG.W - margin)) / margin) ** 1.2;
  if (me.y < margin) wy += ((margin - me.y) / margin) ** 1.2;
  else if (me.y > CFG.H - margin) wy -= ((me.y - (CFG.H - margin)) / margin) ** 1.2;
  return [wx, wy];
}

function findImminentThreat(
  me,
  projectiles,
  prefDx,
  prefDy,
  maxTtc = 0.45,
  safetyPad = 10,
  multiBulletSafe = false
) {
  let bestTtc = maxTtc;
  let bestEx = 0;
  let bestEy = 0;
  let bestProj = null;
  const cx = CFG.W * 0.5;
  const cy = CFG.H * 0.5;
  const enemyProjs = [];

  for (const p of projectiles) {
    if (p.ownerId === me.id) continue;
    enemyProjs.push(p);
    const vSq = p.vx * p.vx + p.vy * p.vy;
    if (vSq < 1e-5) continue;

    const rx = me.x - p.x;
    const ry = me.y - p.y;
    const ttc = (rx * p.vx + ry * p.vy) / vSq;
    if (ttc <= 0 || ttc >= bestTtc) continue;

    const closeX = p.x + p.vx * ttc;
    const closeY = p.y + p.vy * ttc;
    const offX = me.x - closeX;
    const offY = me.y - closeY;
    const missDist = Math.hypot(offX, offY);

    if (missDist > me.radius + p.radius + safetyPad) continue;

    bestTtc = ttc;
    bestProj = p;
    if (missDist > 4.0) {
      bestEx = offX / missDist;
      bestEy = offY / missDist;
    } else {
      const spd = Math.sqrt(vSq);
      const px1 = -p.vy / spd;
      const py1 = p.vx / spd;
      const px2 = p.vy / spd;
      const py2 = -p.vx / spd;
      const [toCx, toCy] = normalizeVec(cx - me.x, cy - me.y);
      const s1 = px1 * prefDx + py1 * prefDy + 0.6 * (px1 * toCx + py1 * toCy);
      const s2 = px2 * prefDx + py2 * prefDy + 0.6 * (px2 * toCx + py2 * toCy);
      [bestEx, bestEy] = s1 >= s2 ? [px1, py1] : [px2, py2];
    }
  }

  if (bestTtc >= maxTtc || !bestProj) {
    return { evX: 0, evY: 0, ttc: Infinity };
  }

  if (multiBulletSafe && enemyProjs.length > 1) {
    const spd = Math.max(1e-5, Math.hypot(bestProj.vx, bestProj.vy));
    const ux = bestProj.vx / spd;
    const uy = bestProj.vy / spd;
    const px1 = -uy;
    const py1 = ux;
    const px2 = uy;
    const py2 = -ux;
    const candidates = [
      [bestEx, bestEy],
      [px1, py1],
      [px2, py2],
      normalizeVec(px1 - ux * 0.4, py1 - uy * 0.4),
      normalizeVec(px2 - ux * 0.4, py2 - uy * 0.4),
    ];
    const lookahead = Math.min(0.20, bestTtc + 0.04);
    let bestScore = -1e9;
    for (const [candX, candY] of candidates) {
      const fx = clampVal(me.x + candX * CFG.SPEED * lookahead, me.radius, CFG.W - me.radius);
      const fy = clampVal(me.y + candY * CFG.SPEED * lookahead, me.radius, CFG.H - me.radius);
      let minClear = 1e9;
      for (const p of enemyProjs) {
        const px = p.x + p.vx * lookahead;
        const py = p.y + p.vy * lookahead;
        const d = Math.hypot(fx - px, fy - py);
        if (d < minClear) minClear = d;
      }
      const score = minClear - 0.02 * Math.hypot(fx - cx, fy - cy);
      if (score > bestScore) {
        bestScore = score;
        bestEx = candX;
        bestEy = candY;
      }
    }
  }

  return { evX: bestEx, evY: bestEy, ttc: bestTtc };
}

class BrowserBot {
  constructor(archetype, difficulty = "normal") {
    this.archetype = archetype;
    this.difficulty = DIFFICULTY_PROFILES[difficulty] ? difficulty : "normal";
    this.profile = DIFFICULTY_PROFILES[this.difficulty];
    this.reset();
  }

  reset() {
    this.strafeSign = Math.random() > 0.5 ? 1 : -1;
    this.nextFlip = 1.5;
    this.estVx = 0;
    this.estVy = 0;
    this.nextReactTime = 0;
    this.lastReactTime = 0;
    this.cachedEvX = 0;
    this.cachedEvY = 0;
    this.cachedTtc = Infinity;
    this.cachedAimNoise = 0;
    this.cachedWantDash = false;
    this.cachedCanFire = true;
  }

  updateTargetVelocity(enemy, alphaMult = 1.0) {
    const alpha = Math.min(0.50, this.profile.emaAlpha * alphaMult);
    let evx = enemy.vx;
    let evy = enemy.vy;
    const spd = Math.hypot(evx, evy);
    if (spd > CFG.SPEED) {
      const s = CFG.SPEED / spd;
      evx *= s;
      evy *= s;
    }
    this.estVx += alpha * (evx - this.estVx);
    this.estVy += alpha * (evy - this.estVy);
  }

  pollThreatPerception(
    arena,
    me,
    prefDx,
    prefDy,
    baseTtc,
    safetyPad,
    jitterMult = 1.0,
    intervalMult = 1.0,
    dashMult = 1.0
  ) {
    const maxTtc = baseTtc * this.profile.ttcScale;
    const effPad = safetyPad + this.profile.padBonus;
    if (arena.elapsed >= this.nextReactTime) {
      const res = findImminentThreat(
        me,
        arena.projectiles,
        prefDx,
        prefDy,
        maxTtc,
        effPad,
        this.difficulty === "hard"
      );
      this.cachedEvX = res.evX;
      this.cachedEvY = res.evY;
      this.cachedTtc = res.ttc;
      const jitter = this.profile.aimJitter * jitterMult;
      this.cachedAimNoise = (Math.random() * 2 - 1) * jitter;
      this.cachedWantDash = Math.random() < Math.min(1.0, this.profile.dashChance * dashMult);
      this.cachedCanFire = Math.random() < this.profile.fireChance;
      this.lastReactTime = arena.elapsed;
      this.nextReactTime = arena.elapsed + this.profile.decisionInterval * intervalMult;
    }

    if (!Number.isFinite(this.cachedTtc)) {
      return { evX: 0, evY: 0, ttc: Infinity, maxTtc };
    }
    const elapsedSince = Math.max(0, arena.elapsed - this.lastReactTime);
    return {
      evX: this.cachedEvX,
      evY: this.cachedEvY,
      ttc: Math.max(0, this.cachedTtc - elapsedSince),
      maxTtc,
    };
  }

  smartAim(me, enemy, baseLead, elapsed = 0) {
    let leadScale = Math.min(1.0, baseLead * this.profile.leadMult);
    if (this.difficulty === "hard" && Math.floor(elapsed / 0.34) % 3 === 2) {
      leadScale *= 0.25;
    }
    const dist = Math.hypot(enemy.x - me.x, enemy.y - me.y);
    const t = Math.min(0.50, dist / CFG.PROJ_SPEED);
    const px = clampVal(enemy.x + this.estVx * t * leadScale, enemy.radius, CFG.W - enemy.radius);
    const py = clampVal(enemy.y + this.estVy * t * leadScale, enemy.radius, CFG.H - enemy.radius);
    return Math.atan2(py - me.y, px - me.x) + this.cachedAimNoise;
  }

  decide(arena) {
    const me = arena.player;
    const enemy = arena.boss;
    const dx = enemy.x - me.x;
    const dy = enemy.y - me.y;
    const dist = Math.max(1e-5, Math.hypot(dx, dy));
    const ux = dx / dist;
    const uy = dy / dist;
    const mb = this.profile.moveBlend;
    const spd = this.profile.speedMult;
    const isHard = this.difficulty === "hard";

    if (this.archetype === "rusher") {
      this.updateTargetVelocity(enemy, isHard ? 1.05 : 0.95);
      let sx = -uy * this.strafeSign;
      let sy = ux * this.strafeSign;
      const [wx, wy] = wallAvoidance(me, isHard ? 75 : 65);

      const intervalMult = this.difficulty === "normal" ? 1.55 : 1.0;
      const dashMult = this.difficulty === "normal" ? 0.72 : 1.0;
      const dodgeScale = isHard ? 1.15 : this.difficulty === "normal" ? 0.65 : 0.95;

      const { evX, evY, ttc, maxTtc } = this.pollThreatPerception(
        arena,
        me,
        sx,
        sy,
        isHard ? 0.38 : 0.33,
        isHard ? 9 : 8,
        isHard ? 1.0 : 1.25,
        intervalMult,
        dashMult
      );

      if ((!isHard || ttc >= maxTtc) && arena.elapsed >= this.nextFlip) {
        this.strafeSign *= -1;
        this.nextFlip = arena.elapsed + 1.1 + Math.random() * 0.9;
        sx = -uy * this.strafeSign;
        sy = ux * this.strafeSign;
      }

      let mx, my;
      if (dist > 135) {
        mx = ux * 0.85 + sx * 0.45 + wx * 0.5;
        my = uy * 0.85 + sy * 0.45 + wy * 0.5;
      } else if (dist < 80) {
        mx = -ux * 0.35 + sx * 0.95 + wx * 0.5;
        my = -uy * 0.35 + sy * 0.95 + wy * 0.5;
      } else {
        mx = sx + wx * 0.5;
        my = sy + wy * 0.5;
      }

      const dw = this.profile.dodgeWeight * dodgeScale;
      let dash = false;
      if (ttc < maxTtc) {
        if (isHard) {
          mx = mx * 0.25 + evX * dw + wx * 0.35;
          my = my * 0.25 + evY * dw + wy * 0.35;
        } else {
          mx = mx * (mb + 0.28) + evX * dw;
          my = my * (mb + 0.28) + evY * dw;
        }
        const dashTrigger = isHard ? 0.14 : this.profile.dashTtc;
        if (ttc < dashTrigger && me.dashCd <= 0 && this.cachedWantDash) {
          mx = ux * 0.60 + evX * 0.80;
          my = uy * 0.60 + evY * 0.80;
          dash = true;
        }
      } else if (dist > (isHard ? 245 : 265) && me.dashCd <= 0 && this.cachedWantDash) {
        mx = ux;
        my = uy;
        dash = true;
      }

      [mx, my] = normalizeVec(mx, my);
      const aimLead = isHard ? 0.92 : 0.64;
      const aim = this.smartAim(me, enemy, aimLead, arena.elapsed);
      const spreadRange = (isHard ? 225 : 195) + this.profile.spreadRangeBonus;
      const spread = this.cachedCanFire && dist < spreadRange && me.spreadCd <= 0;
      return {
        moveX: mx * spd,
        moveY: my * spd,
        fire: this.cachedCanFire && !spread,
        dash,
        spread,
        aimAngle: aim,
      };
    }

    if (this.archetype === "sniper") {
      const isEasy = this.difficulty === "easy";
      this.updateTargetVelocity(enemy, isHard ? 1.08 : 1.35);
      let sx = -uy * this.strafeSign;
      let sy = ux * this.strafeSign;
      const [wx, wy] = wallAvoidance(me, isHard ? 105 : 115);

      const { evX, evY, ttc, maxTtc } = this.pollThreatPerception(
        arena,
        me,
        sx,
        sy,
        isHard ? 0.47 : !isEasy ? 0.46 : 0.44,
        isHard ? 10.5 : 11,
        !isEasy ? 0.70 : 1.0
      );

      if ((isEasy || ttc >= maxTtc) && arena.elapsed >= this.nextFlip) {
        this.strafeSign *= -1;
        this.nextFlip = arena.elapsed + 1.6 + Math.random() * 1.2;
        sx = -uy * this.strafeSign;
        sy = ux * this.strafeSign;
      }

      let mx, my;
      if (isHard) {
        const radial = dist > 250 ? 0.48 : dist < 185 ? -0.42 : 0;
        mx = ux * radial + sx * 1.15 + wx * 1.30;
        my = uy * radial + sy * 1.15 + wy * 1.30;
      } else {
        const minRange = !isEasy ? 205 : 260;
        const maxRange = !isEasy ? 275 : 360;
        if (dist < minRange) {
          mx = -ux * 0.65 + sx * 0.85 + wx * 1.6;
          my = -uy * 0.65 + sy * 0.85 + wy * 1.6;
        } else if (dist > maxRange) {
          mx = ux * 0.65 + sx * 0.80 + wx * 1.2;
          my = uy * 0.65 + sy * 0.80 + wy * 1.2;
        } else {
          mx = sx * 1.1 + wx * 1.5;
          my = sy * 1.1 + wy * 1.5;
        }
      }

      const dodgeMult = isHard ? 1.32 : !isEasy ? 1.25 : 1.18;
      const dw = this.profile.dodgeWeight * dodgeMult;
      const sMb = mb * (isHard ? 1.0 : 0.60);
      let dash = false;
      if (ttc < maxTtc) {
        mx = mx * sMb + evX * dw + wx * 0.45;
        my = my * sMb + evY * dw + wy * 0.45;
        if (ttc < this.profile.dashTtc && me.dashCd <= 0 && this.cachedWantDash) dash = true;
      } else if (isEasy && dist < 130 && me.dashCd <= 0 && this.cachedWantDash) {
        mx = -ux * 0.6 + sx * 0.8 + wx * 1.2;
        my = -uy * 0.6 + sy * 0.8 + wy * 1.2;
        dash = true;
      }

      [mx, my] = normalizeVec(mx, my);
      const aimLead = isHard ? 0.98 : 0.96;
      const aim = this.smartAim(me, enemy, aimLead, arena.elapsed);
      const spreadRange =
        (isHard ? 215 : !isEasy ? 215 : 155) + this.profile.spreadRangeBonus;
      const spread = this.cachedCanFire && dist < spreadRange && me.spreadCd <= 0;
      return {
        moveX: mx * spd,
        moveY: my * spd,
        fire: this.cachedCanFire && !spread,
        dash,
        spread,
        aimAngle: aim,
      };
    }

    // DodgerBot
    this.updateTargetVelocity(enemy, isHard ? 1.05 : 1.0);
    let sx = -uy * this.strafeSign;
    let sy = ux * this.strafeSign;
    const [wx, wy] = wallAvoidance(me, 100);

    const { evX, evY, ttc, maxTtc } = this.pollThreatPerception(
      arena,
      me,
      sx,
      sy,
      0.46,
      isHard ? 10 : 11,
      isHard ? 1.0 : 1.30
    );
    if (ttc >= maxTtc && arena.elapsed >= this.nextFlip) {
      this.strafeSign *= -1;
      this.nextFlip = arena.elapsed + 1.2 + Math.random();
      sx = -uy * this.strafeSign;
      sy = ux * this.strafeSign;
    }

    const highR = isHard ? 215 : 250;
    const lowR = isHard ? 140 : 155;
    const radial = dist > highR ? 0.55 : dist < lowR ? -0.50 : 0;
    let mx = ux * radial + sx * 1.1 + wx * 1.30;
    let my = uy * radial + sy * 1.1 + wy * 1.30;

    const dw = this.profile.dodgeWeight * 1.30;
    let dash = false;
    if (ttc < maxTtc) {
      mx = mx * mb + evX * dw + wx * 0.45;
      my = my * mb + evY * dw + wy * 0.45;
      if (ttc < this.profile.dashTtc && me.dashCd <= 0 && this.cachedWantDash) dash = true;
    }

    [mx, my] = normalizeVec(mx, my);
    const aimLead = isHard ? 0.92 : 0.62;
    const aim = this.smartAim(me, enemy, aimLead, arena.elapsed);
    const spreadRange = (isHard ? 190 : 195) + this.profile.spreadRangeBonus;
    const spread = this.cachedCanFire && dist < spreadRange && me.spreadCd <= 0;
    return {
      moveX: mx * spd,
      moveY: my * spd,
      fire: this.cachedCanFire && !spread,
      dash,
      spread,
      aimAngle: aim,
    };
  }
}