function leadAimAngle(me, enemy, projSpeed) {
  const dx = enemy.x - me.x;
  const dy = enemy.y - me.y;
  const dist = Math.hypot(dx, dy);
  const t = dist / Math.max(1, projSpeed);
  const px = enemy.x + enemy.vx * t * 0.75;
  const py = enemy.y + enemy.vy * t * 0.75;
  return Math.atan2(py - me.y, px - me.x);
}

function findClosestThreat(me, projectiles, maxDist = 170) {
  let closest = null;
  let closestDist = maxDist;
  for (const p of projectiles) {
    if (p.ownerId === me.id) continue;
    const rx = me.x - p.x;
    const ry = me.y - p.y;
    const dist = Math.hypot(rx, ry);
    if (dist >= closestDist || dist < 1e-5) continue;
    const spd = Math.hypot(p.vx, p.vy);
    if (spd > 1e-5 && (rx * p.vx + ry * p.vy) / (dist * spd) > 0.45) {
      closest = p;
      closestDist = dist;
    }
  }
  return { threat: closest, dist: closestDist };
}

function dodgeVector(me, proj, arenaW, arenaH) {
  const spd = Math.max(1e-5, Math.hypot(proj.vx, proj.vy));
  const px1 = -proj.vy / spd;
  const py1 = proj.vx / spd;
  const px2 = proj.vy / spd;
  const py2 = -proj.vx / spd;
  const cx = arenaW * 0.5;
  const cy = arenaH * 0.5;
  const d1 = Math.hypot(me.x + px1 * 60 - cx, me.y + py1 * 60 - cy);
  const d2 = Math.hypot(me.x + px2 * 60 - cx, me.y + py2 * 60 - cy);
  return d1 < d2 ? [px1, py1] : [px2, py2];
}

function wallAvoidance(me, arenaW, arenaH, margin = 80) {
  let wx = 0;
  let wy = 0;
  if (me.x < margin) wx += (margin - me.x) / margin;
  else if (me.x > arenaW - margin) wx -= (me.x - (arenaW - margin)) / margin;
  if (me.y < margin) wy += (margin - me.y) / margin;
  else if (me.y > arenaH - margin) wy -= (me.y - (arenaH - margin)) / margin;
  return [wx, wy];
}

class BrowserBot {
  constructor(archetype) {
    this.archetype = archetype;
    this.reset();
  }

  reset() {
    this.strafeSign = Math.random() > 0.5 ? 1 : -1;
    this.nextFlip = 1.8;
    this.phase = Math.random() * Math.PI * 2;
    this.freq = 2.3;
  }

  decide(arena) {
    const me = arena.player;
    const enemy = arena.boss;
    const dx = enemy.x - me.x;
    const dy = enemy.y - me.y;
    const dist = Math.max(1e-5, Math.hypot(dx, dy));
    const ux = dx / dist;
    const uy = dy / dist;
    const aim = leadAimAngle(me, enemy, CFG.PROJ_SPEED);

    if (this.archetype === "rusher") {
      if (arena.elapsed >= this.nextFlip) {
        this.strafeSign *= -1;
        this.nextFlip = arena.elapsed + 1.4 + Math.random() * 1.2;
      }
      const sx = -uy * this.strafeSign;
      const sy = ux * this.strafeSign;
      let mx, my;
      if (dist > 140) {
        mx = ux * 0.85 + sx * 0.35;
        my = uy * 0.85 + sy * 0.35;
      } else if (dist < 85) {
        mx = -ux * 0.4 + sx * 0.9;
        my = -uy * 0.4 + sy * 0.9;
      } else {
        mx = sx;
        my = sy;
      }
      const { threat, dist: tDist } = findClosestThreat(me, arena.projectiles, 110);
      let dash = false;
      if (threat && tDist < 62 && me.dashCd <= 0) {
        mx = ux * 0.7 + sx * 0.5;
        my = uy * 0.7 + sy * 0.5;
        dash = true;
      } else if (dist > 280 && me.dashCd <= 0) {
        mx = ux;
        my = uy;
        dash = true;
      }
      const spread = dist < 210 && me.spreadCd <= 0;
      return { moveX: mx, moveY: my, fire: !spread, dash, spread, aimAngle: aim };
    }

    if (this.archetype === "sniper") {
      if (arena.elapsed >= this.nextFlip) {
        this.strafeSign *= -1;
        this.nextFlip = arena.elapsed + 1.8 + Math.random() * 1.4;
      }
      const sx = -uy * this.strafeSign;
      const sy = ux * this.strafeSign;
      const [wx, wy] = wallAvoidance(me, CFG.W, CFG.H, 90);
      let mx, my;
      if (dist < 290) {
        mx = -ux * 0.8 + sx * 0.5 + wx * 1.1;
        my = -uy * 0.8 + sy * 0.5 + wy * 1.1;
      } else if (dist > 400) {
        mx = ux * 0.5 + sx * 0.7 + wx;
        my = uy * 0.5 + sy * 0.7 + wy;
      } else {
        mx = sx * 0.9 + wx * 1.1;
        my = sy * 0.9 + wy * 1.1;
      }
      const { threat, dist: tDist } = findClosestThreat(me, arena.projectiles, 185);
      let dash = false;
      if (threat) {
        const [ddx, ddy] = dodgeVector(me, threat, CFG.W, CFG.H);
        mx = mx * 0.35 + ddx * 1.2;
        my = my * 0.35 + ddy * 1.2;
        if (tDist < 68 && me.dashCd <= 0) dash = true;
      } else if (dist < 130 && me.dashCd <= 0) {
        mx = -ux + wx;
        my = -uy + wy;
        dash = true;
      }
      const spread = dist < 170 && me.spreadCd <= 0;
      return { moveX: mx, moveY: my, fire: !spread, dash, spread, aimAngle: aim };
    }

    // Default: dodger
    const weave = Math.sin(arena.elapsed * this.freq + this.phase);
    const sx = -uy * weave;
    const sy = ux * weave;
    const radial = dist > 260 ? 0.45 : dist < 170 ? -0.45 : 0;
    const [wx, wy] = wallAvoidance(me, CFG.W, CFG.H, 85);
    let mx = ux * radial + sx + wx * 1.2;
    let my = uy * radial + sy + wy * 1.2;

    const { threat, dist: tDist } = findClosestThreat(me, arena.projectiles, 190);
    let dash = false;
    if (threat) {
      const [ddx, ddy] = dodgeVector(me, threat, CFG.W, CFG.H);
      mx = ddx * 1.4 + wx * 0.5;
      my = ddy * 1.4 + wy * 0.5;
      if (tDist < 75 && me.dashCd <= 0) dash = true;
    }
    const spread = dist < 245 && me.spreadCd <= 0;
    return { moveX: mx, moveY: my, fire: !spread, dash, spread, aimAngle: aim };
  }
}