// All coordinates are observed Cα positions. Only the camera transforms them.
const clamp = (x, lo, hi) => Math.max(lo, Math.min(x, hi));
const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const identity = () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

// Rotate the camera basis about a screen axis so each drag starts at the last pose.
function turn(basis, a, b, angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  const u = basis[a], v = basis[b];
  basis[a] = u.map((x, i) => c * x + s * v[i]);
  basis[b] = v.map((x, i) => c * x - s * u[i]);
}

// Fit in projection rather than fitting a bounding sphere. A single long tail
// can otherwise shrink a globular domain to a tiny fraction of the viewport.
function fit(points, basis, width, height) {
  let left = Infinity, right = -Infinity, bottom = Infinity, top = -Infinity;
  let xSum = 0, ySum = 0, xx = 0, yy = 0, xy = 0;
  for (const point of points) {
    const x = dot(point, basis[0]), y = dot(point, basis[1]);
    left = Math.min(left, x);
    right = Math.max(right, x);
    bottom = Math.min(bottom, y);
    top = Math.max(top, y);
    xSum += x;
    ySum += y;
    xx += x * x;
    yy += y * y;
    xy += x * y;
  }
  const n = points.length;
  const det = (xx - xSum ** 2 / n) * (yy - ySum ** 2 / n) - (xy - xSum * ySum / n) ** 2;
  const scale = Math.min((width - 96) / Math.max(1, right - left),
    (height - 118) / Math.max(1, top - bottom));
  return {
    scale,
    x: (left + right) / 2,
    y: (top + bottom) / 2,
    area: scale ** 2 * Math.sqrt(Math.max(0, det)),
  };
}

function initialBasis(points, width, height) {
  // Choose the largest projected covariance ellipse that fits the viewport.
  // This camera choice only uses coordinates, never contact scores.
  let best = identity(), area = -1;
  for (let direction = 0; direction < 24; direction++) {
    const basis = identity();
    turn(basis, 0, 2, direction * Math.PI * (3 - Math.sqrt(5)));
    turn(basis, 1, 2, Math.asin(direction / 24));
    for (let roll = 0; roll < 8; roll++) {
      const candidate = fit(points, basis, width, height);
      if (candidate.area > area) {
        area = candidate.area;
        best = basis.slice();
      }
      turn(basis, 0, 1, Math.PI / 8);
    }
  }
  return best;
}

function context(canvas) {
  const scale = Math.min(window.devicePixelRatio || 1, 3);
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const w = Math.round(scale * width), h = Math.round(scale * height);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

function line(ctx, a, b, color, width) {
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.stroke();
}

function dotAt(ctx, p, radius, color) {
  ctx.beginPath();
  ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
}

function ball(ctx, p, radius, color) {
  const shade = ctx.createRadialGradient(p.x - .32 * radius, p.y - .4 * radius, .1,
    p.x, p.y, radius);
  shade.addColorStop(0, "#ffffffaf");
  shade.addColorStop(.5, color);
  shade.addColorStop(1, "#08142688");
  dotAt(ctx, p, radius, color);
  dotAt(ctx, p, radius, shade);
}

function label(ctx, p, text, w, h, points) {
  // Place the callout away from the structure and the controls on the right.
  const right = w - 64;
  ctx.font = "600 12px -apple-system, system-ui, sans-serif";
  const size = Math.min(right - 8, ctx.measureText(text).width + 20);
  let x, y, best = Infinity;
  for (const u of [30, -size - 30, -size / 2]) {
    for (const v of [-49, 23, -89, 63]) {
      const left = clamp(p.x + u, 6, right - size);
      const top = clamp(p.y + v, 50, h - 66);
      let penalty = Math.hypot(left + size / 2 - p.x, top + 13 - p.y) / 100;
      for (const q of points) {
        if (q.x < left - q.radius - 5 || q.x > left + size + q.radius + 5 ||
            q.y < top - q.radius - 5 || q.y > top + 31 + q.radius) continue;
        penalty += q === p ? 5000 : 1;
      }
      if (penalty < best) {
        x = left;
        y = top;
        best = penalty;
      }
    }
  }
  const r = p.radius + 5;
  const dx = x + size / 2 - p.x, dy = y + 13 - p.y;
  const k = r / Math.max(1, Math.hypot(dx, dy));
  line(ctx, {x: p.x + k * dx, y: p.y + k * dy}, {x: x + size / 2, y: y + 13}, "#d5e7f5", 1);
  ctx.beginPath();
  ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
  ctx.strokeStyle = "#071019";
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 1.75;
  ctx.stroke();
  ctx.beginPath();
  ctx.roundRect(x, y, size, 26, 6);
  ctx.fillStyle = "#091320f7";
  ctx.fill();
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#a7bed1";
  ctx.stroke();
  ctx.fillStyle = "#fff";
  ctx.fillText(text, x + 10, y + 17, size - 20);
}

export class StructureView {
  constructor(canvas, strip, select, hover) {
    this.canvas = canvas;
    this.strip = strip;
    this.select = select;
    this.hover = hover;
    this.points = [];
    this.drag = null;
    this.selected = 0;
    this.hovered = null;
    this.interactions();
    this.observer = new ResizeObserver(() => this.request());
    this.observer.observe(canvas);
    this.observer.observe(strip);
  }

  setStructure(residues, contextChains = [], preserve = false) {
    const coords = residues.map(r => r.ca);
    const camera = preserve && this.basis;
    this.background = contextChains.map(chain => chain.trace.map(([position, ...ca]) => ({position, ca})));
    const all = coords.concat(this.background.flat().map(p => p.ca));
    const center = [0, 1, 2].map(i => {
      const xs = all.map(p => p[i]);
      return (Math.min(...xs) + Math.max(...xs)) / 2;
    });
    this.points = coords.map(p => p.map((x, i) => x - center[i]));
    this.backdrop = this.background.map(chain => chain.map(({ca, position}) => ({
      position, xyz: ca.map((x, i) => x - center[i]),
    })));
    this.visible = this.points.concat(this.backdrop.flat().map(p => p.xyz));
    this.extent = Math.max(1, ...this.visible.map(p => Math.hypot(...p)));
    this.edges = [];
    for (let i = 1; i < coords.length; i++) {
      const a = residues[i - 1], b = residues[i];
      const missing = Number.isInteger(a.position) && Number.isInteger(b.position)
        && a.position + 1 !== b.position;
      if (!missing && a.chain === b.chain && dist(a.ca, b.ca) <= 4.5) this.edges.push([i - 1, i]);
    }
    this.projected = [];
    this.drag = null;
    this.hovered = null;
    this.selected = 0;
    if (camera) {
      this.center = null;
      this.scale = 1;
      this.request();
    } else this.reset();
  }

  setRanking(styles) {
    this.styles = styles;
    this.request();
  }

  setSelection(index, hover) {
    const p = this.projected[index];
    if (index !== this.selected && p && (this.center ||
        p.x < 15 || p.x > this.canvas.clientWidth - 50 ||
        p.y < 45 || p.y > this.canvas.clientHeight - 45)) {
      this.center = this.points[index];
    }
    this.selected = index;
    this.hovered = hover;
    this.request();
  }

  request() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = null;
      if (!this.points.length || !this.canvas.clientWidth) return;
      this.draw();
      this.drawStrip();
    });
  }

  reset() {
    this.scale = 1;
    this.center = null;
    this.basis = initialBasis(this.visible, this.canvas.clientWidth, this.canvas.clientHeight);
    this.request();
  }

  rotate(dx, dy) {
    turn(this.basis, 0, 2, dx);
    turn(this.basis, 1, 2, dy);
    this.request();
  }

  focus() {
    this.center = this.points[this.selected];
    this.scale = 2;
    this.request();
  }

  zoom(factor) {
    this.scale = clamp(this.scale * factor, .45, 10);
    this.request();
  }

  project(width, height) {
    const pose = fit(this.visible, this.basis, width, height);
    const scale = Math.max(.01, pose.scale) * this.scale;
    const [u, v, z] = this.basis;
    const dx = width / 2 - 15 - scale * (this.center ? dot(this.center, u) : pose.x);
    const dy = height / 2 + scale * (this.center ? dot(this.center, v) : pose.y);
    const base = clamp(scale * .64, 1.45, 7);
    this.backProjected = this.backdrop.map(chain => chain.map(({xyz, position}) => ({
      x: dx + scale * dot(xyz, u),
      y: dy - scale * dot(xyz, v),
      xyz, position,
    })));
    this.projected = this.points.map((point, i) => ({
      x: dx + scale * dot(point, u),
      y: dy - scale * dot(point, v),
      z: dot(point, z) / this.extent,
      radius: this.styles[i].top ? base * 1.3 + 1.6 : base,
      i,
    }));
    return base;
  }

  draw() {
    const {ctx, width, height} = context(this.canvas);
    const base = this.project(width, height);
    const points = this.projected;
    const parts = points.slice();
    for (const [i, j] of this.edges) {
      const a = points[i], b = points[j];
      parts.push({a, b, z: .5 * (a.z + b.z)});
    }
    parts.sort((a, b) => a.z - b.z);
    ctx.lineCap = "round";
    // Muted background traces are display-only. Each is a separate path,
    // so adjacent chain IDs and gaps can never create spurious connections.
    for (const chain of this.backProjected) {
      ctx.beginPath();
      let last;
      for (const p of chain) {
        if (last && p.position === last.position + 1 && dist(p.xyz, last.xyz) <= 4.5) {
          ctx.lineTo(p.x, p.y);
        } else ctx.moveTo(p.x, p.y);
        last = p;
      }
      ctx.strokeStyle = "#b290ea88";
      ctx.lineWidth = Math.max(1.2, base * .83);
      ctx.stroke();
      for (const p of chain) dotAt(ctx, p, Math.max(1, base * .57), "#c8adff70");
    }
    for (const part of parts) {
      ctx.globalAlpha = .8 + .19 * part.z;
      if (part.a) {
        const {a, b} = part;
        const fill = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
        fill.addColorStop(0, this.styles[a.i].trace);
        fill.addColorStop(1, this.styles[b.i].trace);
        line(ctx, a, b, "#0b1728", 1.6 * base + 1.4);
        line(ctx, a, b, fill, 1.52 * base);
        const light = p => ({x: p.x - .15 * base, y: p.y - .18 * base});
        line(ctx, light(a), light(b), "#ffffff23", .62 * base);
      } else {
        dotAt(ctx, part, base + .5, "#0b1623");
        ball(ctx, part, base, this.styles[part.i].trace);
      }
    }
    ctx.globalAlpha = 1;
    // Project top-ranked markers above the trace so buried residues remain visible.
    for (const p of parts) {
      if (p.a || !this.styles[p.i].top) continue;
      dotAt(ctx, p, p.radius + 4, "#ffd4841b");
      dotAt(ctx, p, p.radius + 1.1, "#382f28");
      ball(ctx, p, p.radius, this.styles[p.i].color);
    }
    const index = this.hovered ?? this.selected;
    const p = points[index];
    if (p && p.x >= 0 && p.x <= width && p.y >= 0 && p.y <= height) {
      // Mark the selected Cα even if a foreground segment happens to occlude it.
      ball(ctx, p, p.radius, this.styles[index].color);
      label(ctx, p, this.styles[index].note, width, height, points);
    }
  }

  drawStrip() {
    const {ctx, width, height} = context(this.strip);
    const dx = width / this.styles.length;
    const gap = dx > 4 ? 1 : 0;
    for (const [i, style] of this.styles.entries()) {
      ctx.fillStyle = style.color;
      ctx.fillRect(dx * i, 6, Math.max(.5, dx - gap), height - 12);
    }
    const cursor = i => {
      const x = clamp((i + .5) * dx, 2, width - 2);
      ctx.fillStyle = "#071019";
      ctx.fillRect(x - 2, 1, 4, height - 2);
      ctx.fillStyle = "#fff";
      ctx.fillRect(x - 1, 1, 2, height - 2);
      ctx.fillRect(x - 3, 0, 6, 3);
    };
    cursor(this.selected);
    if (this.hovered !== null) cursor(this.hovered);
  }

  pick(event) {
    const bounds = this.canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left, y = event.clientY - bounds.top;
    // The marker under the white ring is drawn last, even above gold markers.
    const marker = this.projected[this.hovered ?? this.selected];
    if (marker && Math.hypot(marker.x - x, marker.y - y) <= marker.radius) return marker.i;
    let best = null, nearest = Infinity;
    for (const p of this.projected) {
      const d = Math.hypot(p.x - x, p.y - y);
      if (d > p.radius + (event.pointerType === "touch" ? 11 : 5)) continue;
      // Prefer a foreground atom when the pointer is inside multiple circles.
      const cost = d <= p.radius ? -2 - p.z - (this.styles[p.i].top ? 3 : 0) : d - p.radius;
      if (cost <= nearest) {
        nearest = cost;
        best = p.i;
      }
    }
    return best;
  }

  interactions() {
    const {canvas, strip} = this;
    canvas.addEventListener("pointerdown", e => {
      if (e.button !== 0 || this.drag) return;
      canvas.setPointerCapture(e.pointerId);
      // Commit the marker seen at press time only if this stays a click.
      this.drag = {id: e.pointerId, x: e.clientX, y: e.clientY, moved: false, picked: this.pick(e)};
      this.hover(this.drag.picked);
    });
    canvas.addEventListener("pointermove", e => {
      if (!this.drag) return this.hover(this.pick(e));
      if (e.pointerId !== this.drag.id) return;
      const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y;
      if (!this.drag.moved) {
        if (Math.hypot(dx, dy) < 3) return;
        this.drag.moved = true;
        this.hover(null);
      }
      this.drag.x = e.clientX;
      this.drag.y = e.clientY;
      this.rotate(dx * .011, -dy * .011);
    });
    canvas.addEventListener("pointerup", e => {
      if (this.drag?.id !== e.pointerId) return;
      const {picked, moved} = this.drag;
      this.drag = null;
      if (!moved && picked !== null) this.select(picked);
    });
    canvas.addEventListener("lostpointercapture", e => {
      if (e.pointerId !== this.drag?.id) return;
      this.drag = null;
      this.hover(null);
    });
    canvas.addEventListener("pointerleave", () => this.hover(null));
    canvas.addEventListener("wheel", e => {
      e.preventDefault();
      this.zoom(Math.exp(-clamp(e.deltaY, -120, 120) * .002));
    }, {passive: false});
    canvas.addEventListener("keydown", e => {
      switch (e.key) {
        case "ArrowUp": this.rotate(0, .15); break;
        case "ArrowDown": this.rotate(0, -.15); break;
        case "ArrowLeft": this.rotate(-.15, 0); break;
        case "ArrowRight": this.rotate(.15, 0); break;
        case "+": case "=": this.zoom(1.25); break;
        case "-": this.zoom(.8); break;
        case "Home": this.reset(); break;
        default: return;
      }
      e.preventDefault();
    });
    const position = e => {
      const rect = strip.getBoundingClientRect();
      const fraction = (e.clientX - rect.left) / rect.width;
      return clamp(Math.floor(fraction * this.points.length), 0, this.points.length - 1);
    };
    strip.addEventListener("pointerdown", e => {
      if (e.button !== 0) return;
      strip.setPointerCapture(e.pointerId);
      this.select(position(e));
    });
    strip.addEventListener("pointermove", e => {
      if (strip.hasPointerCapture(e.pointerId)) this.select(position(e));
      else this.hover(position(e));
    });
    strip.addEventListener("pointerleave", () => this.hover(null));
    strip.addEventListener("keydown", e => {
      const last = this.points.length - 1;
      let index = this.selected;
      switch (e.key) {
        case "ArrowRight": case "ArrowUp": index++; break;
        case "ArrowLeft": case "ArrowDown": index--; break;
        case "Home": index = 0; break;
        case "End": index = last; break;
        default: return;
      }
      this.select(clamp(index, 0, last));
      e.preventDefault();
    });
  }
}
