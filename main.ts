// World's Worst Alarm Clock: Wake the Cat
// A fully procedural, deterministic cartoon renderer (Node stdlib only).
// One caption-free picture, no letters or numerals anywhere: a tiny red
// twin-bell alarm clock trampolining on the belly of a huge orange cat,
// screaming through a megaphone, while the cat — earplugs in, sleep
// bubble intact — refuses to notice a thing.
//
// Rendering: painter's algorithm over signed-distance shapes with
// analytic anti-aliasing, then a hand-rolled PNG encoder (node:zlib).

import { deflateSync } from "node:zlib";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

const W = 1024;
const H = 1024;

// ---------------------------------------------------------------- colours
type RGB = [number, number, number];
const hex = (s: string): RGB => [
  parseInt(s.slice(1, 3), 16),
  parseInt(s.slice(3, 5), 16),
  parseInt(s.slice(5, 7), 16),
];

const INK = hex("#2b1a12"); // warm near-black outline
const NIGHT_TOP = hex("#171f42");
const NIGHT_BOT = hex("#33417a");
const MOON = hex("#ffe9a8");
const STAR = hex("#cdd8ff");
const RUG = hex("#1f6f6b");
const RUG_EDGE = hex("#17514e");
const CAT = hex("#f59a2e");
const CAT_DARK = hex("#d97a16");
const CAT_DEEP = hex("#b85e0d");
const CREAM = hex("#ffe3b3");
const PINK = hex("#ff8fab");
const PINK_DEEP = hex("#e85d84");
const CLOCK_RED = hex("#e63946");
const CLOCK_DEEP = hex("#b81f2d");
const FACE = hex("#fff6e0");
const GOLD = hex("#ffc53d");
const GOLD_DEEP = hex("#e09a12");
const STEEL = hex("#9fb4c7");
const STEEL_DEEP = hex("#5f7a8f");
const SWEAT = hex("#7fd4ff");
const BUBBLE = hex("#bfe6ff");
const SOUND = hex("#ffd23f");
const WHITE = hex("#ffffff");

// ---------------------------------------------------------------- canvas
const px = new Float32Array(W * H * 3);

function blend(x: number, y: number, c: RGB, a: number): void {
  if (a <= 0) return;
  const i = (y * W + x) * 3;
  px[i] += (c[0] - px[i]) * a;
  px[i + 1] += (c[1] - px[i + 1]) * a;
  px[i + 2] += (c[2] - px[i + 2]) * a;
}

// Night gradient backdrop.
for (let y = 0; y < H; y++) {
  const t = y / (H - 1);
  const c: RGB = [
    NIGHT_TOP[0] + (NIGHT_BOT[0] - NIGHT_TOP[0]) * t,
    NIGHT_TOP[1] + (NIGHT_BOT[1] - NIGHT_TOP[1]) * t,
    NIGHT_TOP[2] + (NIGHT_BOT[2] - NIGHT_TOP[2]) * t,
  ];
  for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 3;
    px[i] = c[0];
    px[i + 1] = c[1];
    px[i + 2] = c[2];
  }
}

// ------------------------------------------------------- signed distances
type SDF = (x: number, y: number) => number;

const circle =
  (cx: number, cy: number, r: number): SDF =>
  (x, y) =>
    Math.hypot(x - cx, y - cy) - r;

const ellipse =
  (cx: number, cy: number, rx: number, ry: number, rot = 0): SDF =>
  (x, y) => {
    const dx = x - cx;
    const dy = y - cy;
    const cs = Math.cos(rot);
    const sn = Math.sin(rot);
    const lx = dx * cs + dy * sn;
    const ly = -dx * sn + dy * cs;
    const k = Math.hypot(lx / rx, ly / ry);
    // Approximate distance, good enough for flat cartoon fills + AA.
    return (k - 1) * Math.min(rx, ry);
  };

const capsule =
  (ax: number, ay: number, bx: number, by: number, r: number): SDF =>
  (x, y) => {
    const pax = x - ax;
    const pay = y - ay;
    const bax = bx - ax;
    const bay = by - ay;
    const t = Math.max(
      0,
      Math.min(1, (pax * bax + pay * bay) / (bax * bax + bay * bay)),
    );
    return Math.hypot(pax - bax * t, pay - bay * t) - r;
  };

/** Thick stroke along a polyline (for tails, arms, closed-eye curves). */
const stroke = (pts: [number, number][], r: number): SDF => {
  const segs: SDF[] = [];
  for (let i = 0; i + 1 < pts.length; i++) {
    segs.push(capsule(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], r));
  }
  return (x, y) => Math.min(...segs.map((s) => s(x, y)));
};

/** Smooth curve through points via quadratic sampling, then stroked. */
function curve(pts: [number, number][], r: number): SDF {
  const sampled: [number, number][] = [pts[0]];
  for (let i = 1; i + 1 < pts.length; i++) {
    const [ax, ay] = [
      (pts[i - 1][0] + pts[i][0]) / 2,
      (pts[i - 1][1] + pts[i][1]) / 2,
    ];
    const [bx, by] = [
      (pts[i][0] + pts[i + 1][0]) / 2,
      (pts[i][1] + pts[i + 1][1]) / 2,
    ];
    for (let s = 1; s <= 8; s++) {
      const t = s / 8;
      const u = 1 - t;
      sampled.push([
        u * u * ax + 2 * u * t * pts[i][0] + t * t * bx,
        u * u * ay + 2 * u * t * pts[i][1] + t * t * by,
      ]);
    }
  }
  sampled.push(pts[pts.length - 1]);
  return stroke(sampled, r);
}

const polygon = (pts: [number, number][]): SDF => {
  return (x, y) => {
    let d = Infinity;
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts[i];
      const [xj, yj] = pts[j];
      // distance to edge
      const ex = xj - xi;
      const ey = yj - yi;
      const t = Math.max(
        0,
        Math.min(1, ((x - xi) * ex + (y - yi) * ey) / (ex * ex + ey * ey)),
      );
      d = Math.min(d, Math.hypot(x - xi - ex * t, y - yi - ey * t));
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) {
        inside = !inside;
      }
    }
    return inside ? -d : d;
  };
};

/** Ring sector (arc stroke): centre, radius, half-thickness, angle range. */
const arc =
  (
    cx: number,
    cy: number,
    r: number,
    half: number,
    a0: number,
    a1: number,
  ): SDF =>
  (x, y) => {
    const dx = x - cx;
    const dy = y - cy;
    let a = Math.atan2(dy, dx);
    // Normalise into [a0, a0 + 2PI) so the range test is simple.
    while (a < a0) a += Math.PI * 2;
    while (a >= a0 + Math.PI * 2) a -= Math.PI * 2;
    if (a <= a1) return Math.abs(Math.hypot(dx, dy) - r) - half;
    const ex0 = cx + r * Math.cos(a0);
    const ey0 = cy + r * Math.sin(a0);
    const ex1 = cx + r * Math.cos(a1);
    const ey1 = cy + r * Math.sin(a1);
    return Math.min(Math.hypot(x - ex0, y - ey0), Math.hypot(x - ex1, y - ey1)) - half;
  };

/** Half-plane: keeps the side where dot(p - c, n) < offset (for bell domes). */
const halfPlane =
  (cx: number, cy: number, nx: number, ny: number, offset: number): SDF =>
  (x, y) =>
    (x - cx) * nx + (y - cy) * ny - offset;

const union = (...fs: SDF[]): SDF => (x, y) => Math.min(...fs.map((f) => f(x, y)));
const subtract = (a: SDF, b: SDF): SDF => (x, y) => Math.max(a(x, y), -b(x, y));
const intersect = (a: SDF, b: SDF): SDF => (x, y) => Math.max(a(x, y), b(x, y));

// ---------------------------------------------------------------- painter
interface Shape {
  d: SDF;
  box: [number, number, number, number]; // x0 y0 x1 y1
  fill: RGB;
  outline?: number; // outline half-width in px (0/undefined = none)
  alpha?: number; // overall opacity
}

const shapes: Shape[] = [];
function add(
  d: SDF,
  box: [number, number, number, number],
  fill: RGB,
  outline = 0,
  alpha = 1,
): void {
  shapes.push({ d, box, fill, outline, alpha });
}

function paint(): void {
  for (const s of shapes) {
    const pad = (s.outline ?? 0) + 2;
    const x0 = Math.max(0, Math.floor(s.box[0] - pad));
    const y0 = Math.max(0, Math.floor(s.box[1] - pad));
    const x1 = Math.min(W - 1, Math.ceil(s.box[2] + pad));
    const y1 = Math.min(H - 1, Math.ceil(s.box[3] + pad));
    const alpha = s.alpha ?? 1;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const d = s.d(x + 0.5, y + 0.5);
        if (s.outline && d < s.outline + 1) {
          // Outline band first, fill on top of it.
          blend(x, y, INK, Math.max(0, Math.min(1, s.outline + 0.5 - d)) * alpha);
        }
        if (d < 1) {
          blend(x, y, s.fill, Math.max(0, Math.min(1, 0.5 - d)) * alpha);
        }
      }
    }
  }
}

// ------------------------------------------------------------------ scene
// Stars (fixed hand-placed dots, no randomness anywhere).
const stars: [number, number, number][] = [
  [80, 90, 5], [210, 60, 4], [350, 120, 4], [520, 70, 5], [660, 110, 4],
  [120, 230, 4], [60, 380, 5], [950, 300, 4], [900, 90, 4], [440, 180, 3],
  [740, 60, 3], [30, 540, 4], [980, 470, 4],
];
for (const [sx, sy, sr] of stars) {
  add(circle(sx, sy, sr), [sx - sr, sy - sr, sx + sr, sy + sr], STAR, 0, 0.85);
}
// Crescent moon, top right.
add(
  subtract(circle(905, 130, 62), circle(935, 112, 54)),
  [838, 62, 972, 198],
  MOON,
  5,
);

// Rug the cat has claimed as a bed.
add(ellipse(512, 905, 480, 105), [20, 790, 1004, 1018], RUG_EDGE, 6);
add(ellipse(512, 895, 440, 88), [60, 800, 964, 990], RUG, 0);
add(ellipse(512, 895, 350, 62), [150, 825, 874, 965], hex("#2a8a84"), 0);

// ------------------------------------------------------------- the cat
// Body: one enormous blissful dome.
add(ellipse(520, 700, 445, 265, -0.04), [60, 420, 980, 980], CAT, 9);
// Belly (kept smaller than the body so the cat still reads as a cat).
add(ellipse(480, 760, 275, 168, -0.04), [190, 580, 770, 940], CREAM, 0);
// Body stripes along the back and flank.
for (const [sx, sy, rot] of [
  [205, 560, 0.9], [295, 500, 0.55], [405, 468, 0.25], [150, 690, 1.25], [170, 800, 1.1],
] as [number, number, number][]) {
  add(ellipse(sx, sy, 16, 52, rot), [sx - 60, sy - 60, sx + 60, sy + 60], CAT_DARK);
}
// Shadow + dent where the clock keeps landing on the belly.
add(ellipse(335, 588, 140, 34, -0.05), [185, 545, 490, 632], hex("#e8bd7f"), 0);

// Tail wrapped across the front, stripes and all, tip curled up.
add(
  curve([[168, 838], [190, 912], [360, 952], [580, 950], [745, 918]], 38),
  [110, 785, 800, 1000],
  CAT,
  8,
);
for (const [tx, ty, a] of [
  [255, 930, 0.35], [385, 950, 0.08], [520, 950, -0.05], [650, 935, -0.25],
] as [number, number, number][]) {
  add(
    capsule(tx - 32 * Math.sin(a), ty - 32 * Math.cos(a), tx + 32 * Math.sin(a), ty + 32 * Math.cos(a), 12),
    [tx - 48, ty - 48, tx + 48, ty + 48],
    CAT_DARK,
  );
}
add(capsule(168, 862, 205, 895, 12), [150, 845, 222, 912], CAT_DARK);

// Hind paw flopped toward the viewer, pads up (bottom right).
add(ellipse(855, 800, 105, 82, 0.35), [740, 705, 970, 900], CAT, 8);
add(ellipse(862, 812, 46, 36, 0.35), [805, 765, 920, 860], PINK, 5);
for (const [tx, ty] of [[800, 748], [852, 730], [905, 748]] as [number, number][]) {
  add(ellipse(tx, ty, 20, 25, 0), [tx - 26, ty - 31, tx + 26, ty + 31], PINK, 5);
}
// Front paws curled on the belly, pads up, utterly relaxed.
for (const [pcx, pcy, rot] of [[575, 712, 0.65], [668, 760, 0.85]] as [number, number, number][]) {
  add(ellipse(pcx, pcy, 64, 50, rot), [pcx - 82, pcy - 68, pcx + 82, pcy + 68], CAT, 8);
  add(ellipse(pcx + 6, pcy + 14, 30, 23, rot), [pcx - 32, pcy - 16, pcx + 44, pcy + 44], PINK, 5);
  for (const [ox, oy] of [[-34, -26], [-4, -38], [27, -28]] as [number, number][]) {
    add(ellipse(pcx + ox, pcy + oy, 13, 16, rot), [pcx + ox - 19, pcy + oy - 22, pcx + ox + 19, pcy + oy + 22], PINK, 4);
  }
}
// A modest belly button on a very immodest belly.
add(ellipse(385, 800, 15, 10, 0.3), [362, 782, 408, 818], hex("#e8bd7f"), 0);

// Head: big round, sunk into the body, facing the viewer.
add(circle(775, 500, 198), [565, 290, 985, 710], CAT, 9);
// Ears (the far one flops over, because of course it does).
add(polygon([[640, 385], [600, 235], [745, 300]]), [590, 225, 755, 395], CAT, 8);
add(polygon([[648, 360], [628, 272], [708, 308]]), [618, 262, 718, 370], PINK, 0);
add(polygon([[845, 320], [955, 215], [960, 380]]), [835, 205, 970, 390], CAT, 8);
add(polygon([[862, 330], [930, 262], [935, 355]]), [852, 252, 945, 365], PINK, 0);
// Forehead stripes (kept clear of where the sound blasts land).
for (const [sx, sy, rot] of [[770, 338, 0.1], [825, 340, -0.1]] as [number, number, number][]) {
  add(ellipse(sx, sy, 13, 40, rot), [sx - 48, sy - 48, sx + 48, sy + 48], CAT_DARK);
}
// Cheek fluff + muzzle.
add(ellipse(775, 585, 150, 95), [615, 480, 935, 690], CREAM, 0);
// Closed blissful eyes: two contented downward curves.
add(curve([[640, 478], [682, 505], [726, 480]], 9), [625, 460, 740, 520], INK);
add(curve([[828, 480], [870, 505], [912, 478]], 9), [815, 460, 925, 520], INK);
// Nose + tiny mouth + tongue lolling out.
add(polygon([[748, 548], [802, 548], [775, 580]]), [740, 540, 810, 588], PINK_DEEP, 5);
add(curve([[775, 582], [752, 602], [728, 592]], 6), [715, 572, 788, 615], INK);
add(curve([[775, 582], [798, 604], [822, 596]], 6), [765, 572, 835, 618], INK);
add(ellipse(812, 622, 24, 34, 0.35), [780, 580, 848, 662], PINK, 5);
add(capsule(806, 600, 820, 638, 4), [796, 590, 830, 648], PINK_DEEP);
// Whiskers, drooping with sleep.
for (const [ax, ay, bx, by] of [
  [660, 560, 545, 535], [662, 592, 552, 598], [890, 560, 985, 532], [888, 592, 978, 600],
] as [number, number, number, number][]) {
  add(capsule(ax, ay, bx, by, 4), [Math.min(ax, bx) - 8, Math.min(ay, by) - 8, Math.max(ax, bx) + 8, Math.max(ay, by) + 8], WHITE, 0, 0.9);
}
// THE earplugs: pink, firmly in both ears. Case closed. The near one
// hides behind the megaphone; the far one tells the whole story.
add(circle(655, 345, 30), [618, 308, 692, 382], PINK_DEEP, 6);
add(circle(902, 305, 34), [860, 263, 944, 347], PINK_DEEP, 6);
add(circle(902, 305, 20), [875, 278, 929, 332], PINK, 0);
add(circle(893, 294, 7), [881, 282, 905, 306], WHITE, 0, 0.9);
// Sleep bubble swelling from the nostril, perfectly unbothered.
add(circle(690, 538, 27), [657, 505, 723, 571], hex("#a8dcff"), 3, 0.75);
add(circle(679, 526, 8), [666, 513, 692, 539], WHITE, 0, 0.9);
// Drool thread from the tongue.
add(curve([[820, 650], [826, 690], [818, 722]], 5), [805, 640, 840, 732], BUBBLE, 0, 0.8);
add(circle(818, 732, 10), [802, 716, 834, 748], BUBBLE, 3, 0.8);

// ---------------------------------------------------------- the clock
// It is mid-bounce on the belly, leaning hard toward the cat's ear.
// Motion arcs under its feet + bounce lines.
for (const [ax, ay, bx, by] of [
  [250, 592, 215, 628], [335, 605, 335, 648], [420, 592, 455, 628],
] as [number, number, number, number][]) {
  add(capsule(ax, ay, bx, by, 7), [Math.min(ax, bx) - 12, Math.min(ay, by) - 12, Math.max(ax, bx) + 12, Math.max(ay, by) + 12], CLOCK_RED, 0, 0.85);
}

// Legs: one planted, one kicked up mid-jump. Shoes are little bells.
add(curve([[300, 500], [282, 548], [268, 578]], 13), [245, 490, 320, 600], INK);
add(curve([[390, 505], [452, 522], [488, 488]], 13), [378, 472, 505, 540], INK);
add(ellipse(258, 588, 34, 18, -0.15), [218, 562, 300, 615], CLOCK_DEEP, 6);
add(ellipse(505, 478, 34, 18, 0.6), [463, 440, 548, 516], CLOCK_DEEP, 6);

// Left arm windmilling out to the side, white glove flailing.
add(curve([[222, 430], [148, 425], [112, 372]], 13), [88, 348, 240, 452], INK);
add(union(circle(106, 352, 30), circle(132, 368, 17)), [68, 314, 158, 394], WHITE, 6);
// Flail motion arcs by the glove.
add(arc(106, 352, 56, 6, Math.PI * 0.95, Math.PI * 1.55), [35, 282, 178, 425], SOUND);
add(arc(106, 352, 80, 6, Math.PI * 1.0, Math.PI * 1.5), [12, 258, 192, 440], SOUND);

// Bells: two huge gold domes, hammer thrashing between them.
add(curve([[262, 300], [215, 252], [198, 222]], 11), [185, 210, 275, 312], STEEL_DEEP, 5);
add(curve([[412, 300], [458, 252], [476, 222]], 11), [400, 210, 490, 312], STEEL_DEEP, 5);
// Domes with a flat rim facing the clock body, so they read as bells.
add(
  intersect(ellipse(188, 215, 74, 60, -0.5), halfPlane(188, 215, 0.48, 0.88, 26)),
  [105, 145, 275, 285],
  GOLD,
  8,
);
add(
  intersect(ellipse(488, 215, 74, 60, 0.5), halfPlane(488, 215, -0.48, 0.88, 26)),
  [400, 145, 570, 285],
  GOLD,
  8,
);
add(circle(166, 190, 14), [146, 170, 186, 210], hex("#ffe08a"), 0);
add(circle(466, 190, 14), [446, 170, 486, 210], hex("#ffe08a"), 0);
// Hammer thrashing between the bells, motion arcs either side.
add(capsule(338, 292, 302, 220, 9), [288, 202, 352, 305], STEEL_DEEP, 4);
add(circle(298, 212, 20), [272, 186, 324, 238], CLOCK_RED, 6);
add(arc(338, 292, 96, 5, Math.PI * 1.18, Math.PI * 1.42), [235, 185, 355, 300], STEEL, 0, 0.8);
add(arc(338, 292, 96, 5, Math.PI * 1.58, Math.PI * 1.82), [322, 185, 442, 300], STEEL, 0, 0.8);
// Ringing arcs bursting off both bells.
add(arc(188, 215, 102, 7, Math.PI * 0.72, Math.PI * 1.42), [70, 95, 300, 330], SOUND);
add(arc(188, 215, 132, 7, Math.PI * 0.78, Math.PI * 1.36), [40, 65, 330, 355], SOUND);
add(arc(488, 215, 102, 7, Math.PI * 1.58, Math.PI * 2.28), [375, 95, 605, 330], SOUND);
add(arc(488, 215, 132, 7, Math.PI * 1.64, Math.PI * 2.22), [345, 65, 635, 355], SOUND);

// Body: red rim, cream face, plain tick marks (no numerals, ever).
add(circle(338, 405, 138), [192, 259, 484, 551], CLOCK_RED, 9);
add(circle(338, 405, 112), [218, 285, 458, 525], FACE, 6);
for (let i = 0; i < 12; i++) {
  const a = (i / 12) * Math.PI * 2;
  const r0 = i % 3 === 0 ? 84 : 92;
  add(
    capsule(338 + r0 * Math.cos(a), 405 + r0 * Math.sin(a), 338 + 102 * Math.cos(a), 405 + 102 * Math.sin(a), i % 3 === 0 ? 6 : 4),
    [225, 292, 452, 518],
    INK,
  );
}
// Centre pin doubles as a nose; the tick marks and bells say "clock".
add(circle(338, 418, 12), [321, 401, 355, 435], CLOCK_RED, 5);

// Face on the face: bulging eyes locked on the cat, screaming mouth.
add(ellipse(296, 368, 27, 34, -0.15), [262, 328, 330, 410], WHITE, 6);
add(ellipse(362, 362, 27, 34, 0.15), [328, 322, 396, 404], WHITE, 6);
add(circle(308, 372, 11), [292, 356, 324, 388], INK);
add(circle(374, 366, 11), [358, 350, 390, 382], INK);
add(circle(312, 367, 4), [304, 359, 320, 375], WHITE);
add(circle(378, 361, 4), [370, 353, 386, 369], WHITE);
// Brows up in despair.
add(curve([[266, 330], [292, 316], [320, 326]], 7), [255, 305, 330, 342], INK);
add(curve([[336, 322], [364, 308], [390, 320]], 7), [326, 297, 400, 334], INK);
// Wide-open screaming mouth with tongue.
add(ellipse(338, 462, 40, 34, 0), [290, 420, 386, 504], hex("#7a1f2b"), 6);
add(ellipse(338, 482, 26, 15, 0), [306, 460, 370, 504], PINK, 0);
add(ellipse(338, 440, 30, 10, 0), [302, 424, 374, 456], WHITE, 0);
// Rosy strain cheeks.
add(circle(258, 438, 17), [236, 416, 280, 460], PINK, 0, 0.65);
add(circle(420, 432, 17), [398, 410, 442, 454], PINK, 0, 0.65);

// Right arm thrusting the megaphone at the cat's plugged ear.
add(curve([[448, 430], [505, 405], [540, 392]], 13), [435, 372, 558, 448], INK);
add(circle(545, 390, 24), [516, 361, 574, 419], WHITE, 6);
// Megaphone cone.
add(polygon([[548, 368], [660, 300], [660, 452], [548, 414]]), [540, 292, 668, 460], STEEL, 8);
add(ellipse(660, 376, 26, 78, 0), [626, 290, 694, 462], CLOCK_RED, 8);
add(ellipse(660, 376, 14, 56, 0), [640, 312, 682, 440], hex("#7a1f2b"), 0);
add(capsule(566, 414, 560, 458, 10), [545, 405, 580, 470], STEEL_DEEP, 5);

// Sound blasts from the megaphone, dying against the earplug.
add(arc(672, 376, 50, 9, -0.62, 0.62), [665, 305, 738, 448], SOUND);
add(arc(672, 376, 88, 9, -0.55, 0.55), [700, 272, 776, 480], SOUND);
// Little impact stars where the noise bounces off, harmlessly.
for (const [sx, sy, sr] of [[700, 300, 16], [728, 452, 13], [768, 368, 11]] as [number, number, number][]) {
  add(
    union(capsule(sx - sr, sy, sx + sr, sy, 5), capsule(sx, sy - sr, sx, sy + sr, 5)),
    [sx - sr - 8, sy - sr - 8, sx + sr + 8, sy + sr + 8],
    SOUND,
  );
}

// Sweat flying off the clock in every direction.
for (const [sx, sy, rot, s] of [
  [205, 320, -0.9, 1], [478, 330, 0.9, 0.9], [250, 255, -0.4, 0.8],
  [440, 262, 0.5, 0.8], [180, 430, -1.2, 0.85],
] as [number, number, number, number][]) {
  const dir: [number, number] = [Math.sin(rot), -Math.cos(rot)];
  const perp: [number, number] = [Math.cos(rot), Math.sin(rot)];
  const tip: [number, number] = [sx + 40 * s * dir[0], sy + 40 * s * dir[1]];
  add(
    union(
      circle(sx, sy, 15 * s),
      polygon([
        [sx - 12 * s * perp[0], sy - 12 * s * perp[1]],
        [sx + 12 * s * perp[0], sy + 12 * s * perp[1]],
        tip,
      ]),
    ),
    [sx - 42, sy - 48, sx + 42, sy + 24],
    SWEAT,
    4,
  );
}

paint();

// ---------------------------------------------------------------- PNG out
const crcTable = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  crcTable[n] = c;
}
function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([len, body, crc]);
}

const raw = Buffer.alloc(H * (1 + W * 3));
for (let y = 0; y < H; y++) {
  raw[y * (1 + W * 3)] = 0; // filter: none
  for (let x = 0; x < W; x++) {
    const src = (y * W + x) * 3;
    const dst = y * (1 + W * 3) + 1 + x * 3;
    raw[dst] = Math.max(0, Math.min(255, Math.round(px[src])));
    raw[dst + 1] = Math.max(0, Math.min(255, Math.round(px[src + 1])));
    raw[dst + 2] = Math.max(0, Math.min(255, Math.round(px[src + 2])));
  }
}
const ihdr = Buffer.alloc(13);
ihdr.writeUInt32BE(W, 0);
ihdr.writeUInt32BE(H, 4);
ihdr[8] = 8; // bit depth
ihdr[9] = 2; // colour type RGB
const png = Buffer.concat([
  Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
  chunk("IHDR", ihdr),
  chunk("IDAT", deflateSync(raw, { level: 9 })),
  chunk("IEND", Buffer.alloc(0)),
]);

const outPath = process.env.OUTPUT_PATH ?? "/output/entry.png";
mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, png);
console.log(`wrote ${outPath} (${png.length} bytes, ${W}x${H})`);
