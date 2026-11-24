// GPU side of the renderer: the same raytracer the engine uses for picking
// (a walk through the rectilinear 3D grid of free/solid cells), run per pixel.
// The scene comes from Rust each frame: a uniform block, a float data texture
// (cut positions, per-plane line grids, hover rectangles, VPLs) and a 3D
// occupancy texture. Output accumulates across frames while nothing changes.

export const VERT = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

export const TRACE = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler3D;

uniform sampler2D uData;   // R32F, 1024 wide
uniform sampler3D uOcc;    // R8, 1 = free
uniform sampler2D uPrev;   // previous accumulation
uniform vec2 uRes;
uniform vec3 uPos, uF, uR, uU;
uniform float uAspect, uTan, uAlpha, uFrame;
uniform int uNWin, uNVpl, uVplOff;
uniform ivec3 uN, uCutOff, uCamCell; // cut counts, their offsets in uData, camera cell
uniform int uNPlanes, uPlaneOff;     // plane table: (axis, sign, pos, nu, nv, off, -, -)
uniform vec4 uHover;                 // on, axis, sign, pos
uniform int uHoverOff, uHoverN;      // rects (u0, u1, v0, v1) in uData
uniform int uMirOff, uMirN;          // mirror floor tiles: uMirN (i, j) pairs in uData, sorted by (j, i)
uniform vec3 uSunTo;                 // direction toward the sun
uniform vec2 uSunSeen;               // how much of the sun the eye sees: through a window, in a mirror
uniform vec3 uTileHover;             // on, i, j: the floor tile under the crosshair
uniform vec4 uPreview;               // on (1: both lines, 2: vertical only, below 2 m), axis, sign, pos
uniform vec2 uPreview2;              // u, v
uniform vec4 uWin[128];              // per window: (axis, sign, pos, area) (ua, va, outside light, -) (u0, u1, v0, v1) (sun direction, -)
out vec4 outColor;

const float PI = 3.14159265;
const float INF = 1e30;
// keep SUN / SKY in sync with src/lib.rs
const float SUN = 4.0, SKY = 8.0, SKY_VIEW = 1.6; // SKY_VIEW: a window seen directly, times its outside light
const float SUN_SPREAD = 0.06; // apparent sun size: soft edges on sunlit patches
const float SHAFT = 45.0;      // sun strength for the light shafts in the air (stronger than on surfaces)
const float SHAFT_SIGMA = 0.012; // a little dust in the air: enough for the light shafts to show
const vec3 SUNCOL = vec3(1.0, 0.88, 0.70);
const vec3 SKYCOL = vec3(0.75, 0.86, 1.0);
const int VPL_PER_PIXEL = 3;
const int WIN_SAMPLES = 3; // windows lighting a pixel per frame (random ones if there are more)
const float WIN_BAR = 0.06;                  // width of the bars between window panes (src/lib.rs WIN_BAR)
const float TILE = 0.6;                      // floor tile size (src/lib.rs TILE)
const vec3 MIRROR = vec3(0.85, 0.87, 0.9);   // mirror tile reflectance (src/lib.rs MIRROR_R)
const float MIRROR_R = 0.85;
const int FOG_STEPS = 3;

uint rs;
float rnd() {
  rs = rs * 747796405u + 2891336453u;
  uint w = ((rs >> ((rs >> 28u) + 4u)) ^ rs) * 277803737u;
  w = (w >> 22u) ^ w;
  return float(w) * (1.0 / 4294967296.0);
}

// No dynamic vector indexing (v[i] with a variable i): ANGLE's Direct3D backend turns each
// one into a generated switch helper, which made the shader take minutes to compile there.
// Components are picked with ?: and written with a bvec mix (a select: safe with INF).
float comp(vec3 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
int comp(ivec3 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
bvec3 axisMask(int i) { return equal(ivec3(i), ivec3(0, 1, 2)); }
vec3 withComp(vec3 v, int i, float x) { return mix(v, vec3(x), axisMask(i)); }

float D(int i) { return texelFetch(uData, ivec2(i & 1023, i >> 10), 0).r; }
float cutv(int a, int i) { return D(comp(uCutOff, a) + i); }
bool isFree(ivec3 c) { return texelFetch(uOcc, c, 0).r > 0.5; }
vec3 unitv(int a, float s) { return withComp(vec3(0.0), a, s); }
ivec2 uvAxes(int a) { return a == 0 ? ivec2(2, 1) : (a == 1 ? ivec2(0, 2) : ivec2(0, 1)); }

// cell index of x along axis a, or -1 outside the grid
int findCell(int a, float x) {
  int lo = 0, hi = comp(uN, a) - 1;
  if (x < cutv(a, 0) || x >= cutv(a, hi)) return -1;
  while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (cutv(a, mid) <= x) lo = mid; else hi = mid; }
  return lo;
}
ivec3 cellAt(vec3 p) { return ivec3(findCell(0, p.x), findCell(1, p.y), findCell(2, p.z)); }

struct Hit { float t; int axis; int k; ivec3 cell; };  // k: cut index of the face plane; cell: free cell in front

const ivec3 FIND_CELL = ivec3(-2); // as a start cell: find the cell containing o

// The one ray march through the grid. Direct3D's shader compiler inlines every call, so it
// must have exactly one call site (radiance()): each extra caller compiled another copy of
// this loop, and the shader never finished compiling on ANGLE's D3D11 backend.
//   escape false: from free cell c, the first face where the ray meets a solid cell or the
//                 edge of the grid (true, with h), or nothing before tmax (false).
//   escape true:  sunlight from outside, from o (outside the room, just past a window): true
//                 if the ray passes through any free cell (another part of the room) before
//                 leaving the grid, false if the way to the sun is clear.
bool march(vec3 o, vec3 d, ivec3 c, float tmax, bool escape, out Hit h) {
  h = Hit(INF, 0, 0, c);
  bvec3 moves = greaterThan(abs(d), vec3(1e-9));
  if (escape) {
    // enter the grid's box
    vec3 lo = vec3(cutv(0, 0), cutv(1, 0), cutv(2, 0));
    vec3 hi = vec3(cutv(0, uN.x - 1), cutv(1, uN.y - 1), cutv(2, uN.z - 1));
    vec3 ta = (lo - o) / d, tb = (hi - o) / d;
    vec3 t0v = mix(vec3(-INF), min(ta, tb), moves), t1v = mix(vec3(INF), max(ta, tb), moves);
    float t0 = max(0.0, max(t0v.x, max(t0v.y, t0v.z))), t1 = min(t1v.x, min(t1v.y, t1v.z));
    bvec3 outside = bvec3(o.x < lo.x || o.x > hi.x, o.y < lo.y || o.y > hi.y, o.z < lo.z || o.z > hi.z);
    if (any(bvec3(!moves.x && outside.x, !moves.y && outside.y, !moves.z && outside.z)) || t1 <= t0) return false;
    o += d * (t0 + 1e-4);
    c = FIND_CELL;
  }
  if (c.x == FIND_CELL.x) { c = cellAt(o); h.cell = c; }
  if (c.x < 0 || c.y < 0 || c.z < 0) return false;
  if (escape && isFree(c)) { h.t = 0.0; return true; }
  vec3 cl = vec3(cutv(0, c.x), cutv(1, c.y), cutv(2, c.z));
  vec3 ch = vec3(cutv(0, c.x + 1), cutv(1, c.y + 1), cutv(2, c.z + 1));
  vec3 tn = mix(vec3(INF), (mix(cl, ch, greaterThan(d, vec3(0.0))) - o) / d, moves);
  for (int it = 0; it < 400; it++) {
    int m = tn.x < tn.y ? (tn.x < tn.z ? 0 : 2) : (tn.y < tn.z ? 1 : 2);
    bvec3 mk = axisMask(m);
    float t = comp(tn, m);
    if (t >= tmax) return false;
    float dm = comp(d, m);
    bool fwd = dm > 0.0;
    int cm = comp(c, m), dc = fwd ? 1 : -1, ncm = cm + dc;
    bool leaves = ncm < 0 || ncm >= comp(uN, m) - 1;
    ivec3 nc = c + ivec3(mk) * dc;
    // a march stops at the edge of the grid, or where the cell ahead is solid (escape: free)
    if (leaves || isFree(nc) == escape) {
      h = Hit(t, m, fwd ? cm + 1 : cm, c);
      return !(leaves && escape);
    }
    c = nc;
    tn = mix(tn, vec3((cutv(m, fwd ? ncm + 1 : ncm) - comp(o, m)) / dm), mk);
  }
  return false;
}

bool isMirror(vec3 p) {
  if (uMirN == 0) return false;
  int ti = int(floor(p.x / TILE)), tj = int(floor(p.z / TILE));
  int lo = 0, hi = uMirN - 1;
  while (lo <= hi) {
    int mid = (lo + hi) >> 1;
    int mi = int(D(uMirOff + 2 * mid)), mj = int(D(uMirOff + 2 * mid + 1));
    if (mi == ti && mj == tj) return true;
    if (mj < tj || (mj == tj && mi < ti)) lo = mid + 1; else hi = mid - 1;
  }
  return false;
}

// Looking at the sun: a blinding disc with a glare veil around it (c = cosine of the
// angle between the view and the sun).
vec3 glare(float c) {
  c = max(c, 0.0);
  return SUNCOL * (40.0 * smoothstep(0.99955, 0.9997, c) + 6.0 * pow(c, 64.0) + 1.5 * pow(c, 8.0));
}

float hitSign(Hit h, vec3 d) { return comp(d, h.axis) > 0.0 ? -1.0 : 1.0; }
float hitPos(Hit h) { return cutv(h.axis, h.k); }

// windows are whole metres, divided into 1 m panes by bars (opaque: they shade the sunlight)
bool onBar(float x, float size) {
  float k = round(x);
  return k >= 1.0 && k <= round(size) - 1.0 && abs(x - k) < WIN_BAR * 0.5;
}

int windowAt(Hit h, float s, vec3 p) {
  float pos = hitPos(h);
  for (int w = 0; w < uNWin; w++) {
    vec4 a = uWin[4 * w];
    if (int(a.x) != h.axis || a.y != s || abs(a.z - pos) > 1e-3) continue;
    vec4 b = uWin[4 * w + 1], r = uWin[4 * w + 2];
    float u = comp(p, int(b.x)), v = comp(p, int(b.y));
    if (u > r.x && u < r.y && v > r.z && v < r.w) return onBar(u - r.x, r.y - r.x) || onBar(v - r.z, r.w - r.z) ? -1 : w;
  }
  return -1;
}

vec3 winPoint(int w, float fu, float fv) {
  vec4 a = uWin[4 * w], b = uWin[4 * w + 1], r = uWin[4 * w + 2];
  vec3 p = withComp(vec3(0.0), int(a.x), a.z);
  p = withComp(p, int(b.x), mix(r.x, r.y, fu));
  return withComp(p, int(b.y), mix(r.z, r.w, fv));
}

int countLE(int off, int n, float x) { int i = 0; while (i < n && D(off + i) <= x) i++; return i; }

// is (u, v) on a drawn line of the plane (axis, s, pos)?
bool onLine(int axis, float s, float pos, float u, float v, float width) {
  for (int i = 0; i < uNPlanes; i++) {
    int t = uPlaneOff + 8 * i;
    if (int(D(t)) != axis || D(t + 1) != s || abs(D(t + 2) - pos) > 1e-3) continue;
    int nu = int(D(t + 3)), nv = int(D(t + 4)), off = int(D(t + 5));
    int usO = off, vsO = off + nu, usegO = off + nu + nv, vsegO = usegO + nu * (nv + 1);
    for (int j = 0; j < nu; j++)
      if (abs(u - D(usO + j)) < width && D(usegO + j * (nv + 1) + countLE(vsO, nv, v)) > 0.5) return true;
    for (int j = 0; j < nv; j++)
      if (abs(v - D(vsO + j)) < width && D(vsegO + j * (nu + 1) + countLE(usO, nu, u)) > 0.5) return true;
    return false;
  }
  return false;
}

vec3 albedo(Hit h, float s, vec3 p, bool mirror) {
  float pos = hitPos(h);
  ivec2 uv = uvAxes(h.axis);
  float u = comp(p, uv.x), v = comp(p, uv.y);
  vec3 a;
  if (h.axis == 1 && s > 0.0 && pos < 1e-3) {
    // the ground
    a = mirror ? vec3(0.06) : vec3(0.40, 0.38, 0.35);
    vec2 f = fract(p.xz / TILE);
    float w = 0.01 + 0.002 * h.t;
    if (f.x < w || f.x > 1.0 - w || f.y < w || f.y > 1.0 - w) a *= 0.8;
    if (uTileHover.x > 0.5 && floor(p.x / TILE) == uTileHover.y && floor(p.z / TILE) == uTileHover.z)
      a = a * vec3(0.93, 1.0, 1.12) + vec3(0.02, 0.03, 0.05);
    return a;
  }
  a = (h.axis == 1 && s < 0.0) ? vec3(0.80, 0.79, 0.76) : vec3(0.78, 0.74, 0.64);
  if (onLine(h.axis, s, pos, u, v, 0.004 + 0.003 * h.t)) a *= 0.3;
  if (uHover.x > 0.5 && int(uHover.y) == h.axis && uHover.z == s && abs(uHover.w - pos) < 1e-3) {
    for (int i = 0; i < uHoverN; i++) {
      int o = uHoverOff + 4 * i;
      if (u >= D(o) && u <= D(o + 1) && v >= D(o + 2) && v <= D(o + 3)) {
        a = a * vec3(0.93, 1.0, 1.12) + vec3(0.02, 0.03, 0.05);
        break;
      }
    }
  }
  return a;
}

void clip(inout float ta, inout float tb, float a, float b, float lo, float hi) {
  if (abs(b) < 1e-9) { if (a < lo || a > hi) tb = ta - 1.0; return; }
  float t1 = (lo - a) / b, t2 = (hi - a) / b;
  ta = max(ta, min(t1, t2));
  tb = min(tb, max(t1, t2));
}

// ---- A pixel's light as a fixed schedule of ray legs, each one march(), all from one loop.
// Every pixel walks the same schedule in the same order (so neighbouring pixels stay in
// step, as structured loops would), skipping the march in slots it has nothing for:
//  for each camera segment (up to 3: mirror tiles reflect the camera ray)
//    the camera leg
//    light shafts in the air: per sampled window, FOG_STEPS points in the sun beam's prism
//      (a sun probe: 2 legs) and FOG_STEPS in its reflection's prism (sun-via-mirror: 3 legs)
//    if the segment ends on a surface: per sampled window a sun probe, a sun-via-mirror
//      probe and a sky ray (1 leg), then VPL_PER_PIXEL rays to the bounce lights (1 leg)
// A sun probe is [down to a mirror tile] -> to the window -> out to the sun (escape).
// Every light found is added to acc already weighted (throughput, albedo, sample weights).
const int LEG_NONE = 0, LEG_CAM = 1, LEG_MIRROR = 2, LEG_WINDOW = 3, LEG_ESCAPE = 4, LEG_VIS = 5;
const int P_CAM = 0, P_SHAFT = 1, P_DIRECT = 2, P_VPL = 3;
const int AFTER_MIRROR = 0, AFTER_SURFACE = 1, AFTER_NOTHING = 2, AFTER_MISS = 3;
const int MAX_SLOTS = 3 * (1 + WIN_SAMPLES * FOG_STEPS * (2 + 3) + WIN_SAMPLES * (2 + 3 + 1) + VPL_PER_PIXEL);

// schedule position (the same in every pixel)
int seg, part, kw, kind, ek, slot;
// this pixel
vec3 acc, thr;                       // light so far, camera path throughput
int after; bool done;                // what the camera segment ended on; nothing left to do
vec3 co, cd, cnext; ivec3 ccell, cnextCell; float segT; // camera segment; where a mirror sends it next
vec3 sp, sn, sK; ivec3 scell;        // shaded surface: point, normal, thr * albedo / PI
int ewin; bool eOn;                  // the sampled window; its shaft prism is not empty
float eTa, eDt, eJ; vec3 eGain, eLd; // shaft prism / sun direction toward it
int leg, pw; vec3 ro, rd, pLd, pM, pGain; ivec3 rc; float rtmax, pTm; // this slot's leg; probe state

// legs per item of the schedule (0: skipped)
int legsNow() {
  if (part == P_SHAFT) return kind == 0 ? 2 : 3;
  if (part == P_DIRECT) return kind == 0 ? 2 : (kind == 1 ? 3 : 1);
  return 1;  // camera, VPL
}

// move the schedule to its next item (uniform), and update what this pixel takes part in
void nextItem() {
  int nW = min(uNWin, WIN_SAMPLES);
  if (part == P_CAM) { part = P_SHAFT; kw = 0; kind = 0; ek = 0; }
  else if (part == P_SHAFT) {
    ek++;
    if (ek == FOG_STEPS) { ek = 0; kind++; if (kind == 2 || uMirN == 0) { kind = 0; kw++; } }
  } else if (part == P_DIRECT) {
    kind++;
    if (kind == 1 && uMirN == 0) kind++;
    if (kind == 3) { kind = 0; kw++; }
  } else ek++;
  if (part == P_SHAFT && kw >= nW) {
    part = P_DIRECT; kw = 0; kind = 0;
    if (after != AFTER_SURFACE && after != AFTER_MIRROR) done = true;
  }
  if (part == P_DIRECT && kw >= nW) { part = P_VPL; ek = 0; }
  if (part == P_VPL && (uNVpl == 0 || ek >= VPL_PER_PIXEL)) {
    part = P_CAM; seg++;
    if (after == AFTER_MIRROR && seg < 3) { thr *= MIRROR; co = cnext; cd.y = -cd.y; ccell = cnextCell; }
    else done = true;
  }
}

// set up the leg toward window pw from x (just above a mirror tile, or the probe's start)
void startWin(vec3 x, ivec3 c) {
  vec4 a = uWin[4 * pw], b = uWin[4 * pw + 1], r = uWin[4 * pw + 2];
  int ax = int(a.x);
  float la = comp(pLd, ax);
  if (la * a.y >= -1e-4) return;  // the window faces away from the sun
  float tw = (a.z - comp(x, ax)) / la;
  vec3 q = x + pLd * tw;
  float qu = comp(q, int(b.x)), qv = comp(q, int(b.y));
  if (tw > 0.0 && qu > r.x && qu < r.y && qv > r.z && qv < r.w) {
    leg = LEG_WINDOW; ro = x; rd = pLd; rc = c; rtmax = tw + 0.02;
  }
}

// sun probe from x (cell c) through window w, toward the sun along ld; gain if it arrives
void startSun(vec3 x, ivec3 c, int w, vec3 ld, bool viaMirror, vec3 gain) {
  pw = w; pLd = ld; pGain = gain;
  if (!viaMirror) { startWin(x, c); return; }
  vec3 lr = vec3(ld.x, -ld.y, ld.z);  // toward the sun's mirror image (downward)
  if (lr.y >= -1e-4 || x.y <= 1e-3) return;
  float tm = -x.y / lr.y;
  vec3 m = x + lr * tm;
  if (!isMirror(m)) return;
  pTm = tm; pM = m;
  leg = LEG_MIRROR; ro = x; rd = lr; rc = c; rtmax = tm + 0.02;
}

// the first slot of a schedule item: set up this pixel's first leg for it, if any
void beginItem() {
  leg = LEG_NONE;
  int nW = min(uNWin, WIN_SAMPLES);
  float wW = float(uNWin) / float(max(nW, 1));  // weight of a sampled window
  bool sun = false, smir = false; vec3 sx, sld, sgain; ivec3 sc;  // a sun probe to start
  if (part == P_CAM) { leg = LEG_CAM; ro = co; rd = cd; rc = ccell; rtmax = INF; return; }
  if (part == P_SHAFT) {
    // light shafts along the camera segment: sun beams (sampled only inside each beam's light
    // prism), direct and reflected up off mirror tiles. Unfolded through the floor, the
    // reflected beam comes straight from the window's mirror image below the ground, so its
    // prism is clipped exactly like the direct beam's, at any distance.
    if (after == AFTER_MISS) return;
    if (kind == 0 && ek == 0) ewin = uNWin <= WIN_SAMPLES ? kw : min(int(rnd() * float(uNWin)), uNWin - 1);
    vec3 beam = uWin[4 * ewin + 3].xyz;
    if (ek == 0) {
      vec4 a = uWin[4 * ewin], b = uWin[4 * ewin + 1], r = uWin[4 * ewin + 2];
      int ax = int(a.x), ua = int(b.x), va = int(b.y);
      bool mir = kind == 1;
      vec3 bd = mir ? vec3(beam.x, -beam.y, beam.z) : beam;  // the (reflected) beam's direction
      vec3 back = -bd;
      float ppos = mir && ax == 1 ? -a.z : a.z;              // (image) window plane
      vec4 pr = mir && va == 1 ? vec4(r.x, r.y, -r.w, -r.z) : r; // wall windows: heights flip under the floor
      // s(t): distance along back from the ray point to the window plane
      float s0 = (ppos - comp(co, ax)) / comp(back, ax), s1 = -comp(cd, ax) / comp(back, ax);
      float ta = 0.0, tb = -comp(beam, ax) * a.y < -1e-4 ? segT : -1.0; // no shaft if the window faces away from the sun
      clip(ta, tb, s0, s1, 0.0, INF);
      clip(ta, tb, comp(co, ua) + comp(back, ua) * s0, comp(cd, ua) + comp(back, ua) * s1, pr.x, pr.y);
      clip(ta, tb, comp(co, va) + comp(back, va) * s0, comp(cd, va) + comp(back, va) * s1, pr.z, pr.w);
      eOn = tb > ta;
      if (!eOn) return;
      float g = 0.55, cs = dot(bd, -cd);
      float ph = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * cs, 1.5));
      eTa = ta; eDt = (tb - ta) / float(FOG_STEPS); eJ = rnd();
      eGain = thr * SUNCOL * (SHAFT * (mir ? MIRROR_R : 1.0) * ph * SHAFT_SIGMA * eDt * wW);
    }
    if (eOn) { sun = true; sx = co + cd * (eTa + (float(ek) + eJ) * eDt); sc = FIND_CELL; sld = -beam; smir = kind == 1; sgain = eGain; }
  } else if (after != AFTER_SURFACE) {
    return;
  } else if (part == P_DIRECT) {
    // light arriving at the surface straight from the windows
    if (kind == 0) {
      ewin = uNWin <= WIN_SAMPLES ? kw : min(int(rnd() * float(uNWin)), uNWin - 1);
      eLd = normalize(-uWin[4 * ewin + 3].xyz + SUN_SPREAD * (vec3(rnd(), rnd(), rnd()) - 0.5));  // toward the sun
      // sun beam: does the line back toward the sun leave through this window?
      float cb = dot(sn, eLd);
      if (cb > 0.0) { sun = true; sx = sp; sc = scell; sld = eLd; smir = false; sgain = sK * SUNCOL * (SUN * cb * wW); }
    } else if (kind == 1) {
      // sun reflected off a mirror tile: from the surface down to the floor, then up to the sun
      float cr = dot(sn, vec3(eLd.x, -eLd.y, eLd.z));
      if (cr > 0.0) { sun = true; sx = sp; sc = scell; sld = eLd; smir = true; sgain = sK * SUNCOL * (SUN * MIRROR_R * cr * wW); }
    } else {
      // sky through the window (area light, one sample)
      vec4 a = uWin[4 * ewin], b = uWin[4 * ewin + 1];
      vec3 l = winPoint(ewin, rnd(), rnd()) - sp;
      float area = a.w, r2 = max(dot(l, l), area * 0.5), dist = sqrt(r2);
      l /= dist;
      float cp = dot(sn, l), cw = -a.y * comp(l, int(a.x));
      if (cp > 0.0 && cw > 0.0) {
        leg = LEG_VIS; ro = sp; rd = l; rc = scell; rtmax = dist - 0.01;
        pGain = sK * SKYCOL * (SKY * b.z * area * cp * cw / r2 * wW);
      }
    }
  } else {
    // VPLs. one bounce: a few random VPLs (spots where window light lands)
    int o = uVplOff + 9 * min(int(rnd() * float(uNVpl)), uNVpl - 1);
    vec3 lp = vec3(D(o), D(o + 1), D(o + 2));
    vec3 ln = vec3(D(o + 3), D(o + 4), D(o + 5));
    vec3 dv = lp - sp;
    float d2 = dot(dv, dv), dist = sqrt(d2);
    vec3 dir = dv / dist;
    float cp = dot(sn, dir), cl = -dot(ln, dir);
    if (cp > 0.0 && cl > 0.0) {
      leg = LEG_VIS; ro = sp; rd = dir; rc = scell; rtmax = dist - 0.01;
      pGain = sK * vec3(D(o + 6), D(o + 7), D(o + 8)) * (cp * cl / (PI * max(d2, 0.25)) * float(uNVpl) / float(VPL_PER_PIXEL));
    }
  }
  if (sun) startSun(sx, sc, ewin, sld, smir, sgain);  // one call site: it holds a loop (isMirror)
}

// the camera ray hit something (wi: the window there, or -1)
void cameraHit(Hit h, int wi) {
  vec3 p = co + cd * h.t;
  float s = hitSign(h, cd);
  segT = h.t;
  bool mirror = h.axis == 1 && s > 0.0 && hitPos(h) < 1e-3 && isMirror(p);  // on a mirror tile
  if (seg < 2 && mirror) {
    // a mirror tile: carry on along the reflected ray (after this segment's shafts)
    after = AFTER_MIRROR; cnext = p + vec3(0.0, 1e-3, 0.0); cnextCell = h.cell;
  } else if (wi >= 0) {
    acc += thr * SKYCOL * (SKY_VIEW * uWin[4 * wi + 1].z);  // as bright as the light reaching it from outside
    after = AFTER_NOTHING;
  } else {
    sn = unitv(h.axis, s);
    sp = p + sn * 1e-3;
    scell = h.cell;
    sK = thr * albedo(h, s, p, mirror) / PI;
    if (seg == 0 && uPreview.x > 0.5 && int(uPreview.y) == h.axis && uPreview.z == s && abs(uPreview.w - hitPos(h)) < 1e-3) {
      ivec2 uv = uvAxes(h.axis);
      float w = 0.003 + 0.002 * h.t;
      if (abs(comp(p, uv.x) - uPreview2.x) < w || (uPreview.x < 1.5 && abs(comp(p, uv.y) - uPreview2.y) < w)) {
        acc += thr * vec3(0.30, 0.24, 0.14);  // L * 0.4 + this
        sK *= 0.4;
      }
    }
    after = AFTER_SURFACE;
  }
}

// a leg's result: set up the probe's next leg (marched in the next slot), or take its light
void legDone(bool hit, Hit h, int wHit) {
  int l = leg;
  leg = LEG_NONE;
  if (l == LEG_CAM) {
    if (hit) cameraHit(h, wHit); else { after = AFTER_MISS; done = true; }
  } else if (l == LEG_MIRROR) {
    if (hit && h.axis == 1 && abs(h.t - pTm) < 0.01) startWin(pM + vec3(0.0, 1e-3, 0.0), h.cell);
  } else if (l == LEG_WINDOW) {
    if (hit && wHit == pw) { leg = LEG_ESCAPE; ro += rd * (h.t + 2e-3); rtmax = INF; }
  } else if (!hit) {
    acc += pGain;  // LEG_ESCAPE: nothing blocks the sun; LEG_VIS: the light is in view
  }
}

vec3 radiance(vec3 o, vec3 d) {
  acc = vec3(0.0); thr = vec3(1.0);
  co = o; cd = d; ccell = uCamCell;
  seg = 0; part = P_CAM; kw = 0; kind = 0; ek = 0; slot = 0;
  after = AFTER_MISS; done = false; leg = LEG_NONE;
  for (int it = 0; it < MAX_SLOTS && !done; it++) {
    if (slot == 0) beginItem();
    if (leg != LEG_NONE) {
      Hit h;
      bool hit = march(ro, rd, rc, rtmax, leg == LEG_ESCAPE, h);
      int wHit = hit && (leg == LEG_CAM || leg == LEG_WINDOW) ? windowAt(h, hitSign(h, rd), ro + rd * h.t) : -1;
      legDone(hit, h, wHit);
    }
    slot++;
    if (slot == legsNow()) { slot = 0; nextItem(); }
  }
  return acc;
}

void main() {
  ivec2 pix = ivec2(gl_FragCoord.xy);
  rs = uint(pix.x) * 1973u + uint(pix.y) * 9277u + uint(uFrame) * 26699u + 1u;
  rnd(); rnd();
  vec2 sc = (vec2(pix) + vec2(rnd(), rnd())) / uRes;
  vec3 d = normalize(uF + uR * ((2.0 * sc.x - 1.0) * uTan) + uU * ((2.0 * sc.y - 1.0) * uTan * uAspect));
  vec3 L = radiance(uPos, d);
  // the sun, if it is in view: through a window, or reflected in a mirror tile
  if (uSunSeen.x > 0.0) L += uSunSeen.x * glare(dot(d, uSunTo));
  if (uSunSeen.y > 0.0) L += uSunSeen.y * MIRROR_R * glare(dot(d, vec3(uSunTo.x, -uSunTo.y, uSunTo.z)));
  L = min(L, vec3(40.0)); // clamp rare fireflies
  vec3 prev = texelFetch(uPrev, pix, 0).rgb;
  outColor = vec4(mix(prev, L, uAlpha), 1.0);
}`;

export const SHOW = `#version 300 es
precision highp float;
uniform sampler2D uAcc;
uniform vec2 uRes;
uniform float uFrame;
out vec4 outColor;
const float EXPOSURE = 2.2;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233)) + uFrame * 0.618) * 43758.5453); }
void main() {
  vec3 c = texelFetch(uAcc, ivec2(gl_FragCoord.xy), 0).rgb;
  vec2 q = gl_FragCoord.xy / uRes * 2.0 - 1.0;
  float vig = 1.0 - 0.22 * dot(q, q);
  vec3 m = 1.0 - exp(-c * EXPOSURE * vig);
  m = pow(m, vec3(1.0 / 2.2)) + (hash(gl_FragCoord.xy) - 0.5) / 255.0;
  outColor = vec4(m, 1.0);
}`;
