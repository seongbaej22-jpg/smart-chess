// 후보 플래너들이 함께 쓰는 좌표, 경로 탐색, 속도 프로파일, 로그 출력.
// 단위는 mm와 초. 원점은 a1 칸의 중심이고, 격자점(node)은 반칸(27.5mm) 간격이다.
#pragma once
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Mask = unsigned __int128;  // 칸 96개(판 64 + 백 대피소 16 + 흑 대피소 16) + 칸에서 벗어난 기물의 자리 32개
constexpr double HALF = 27.5, CELL = 55.0, INF = 1e18, PI = 3.14159265358979323846;
constexpr int NX = 27, NY = 15, NN = NX * NY, CELLS = 96, NS = 128;
constexpr int MAXSLOT = 4, MN = NN + (NS - CELLS) * MAXSLOT;  // 벗어난 자리마다 자석 수만큼 격자점을 덧붙인다
constexpr double XMIN = -165, XMAX = 550, YMIN = 0, YMAX = 385;
constexpr double CLEAR = 25.03;  // 기물 외경 22 + 여유 3 + 계산 오차

struct P { double x = 0, y = 0; };
inline P operator+(P a, P b) { return {a.x + b.x, a.y + b.y}; }
inline P operator-(P a, P b) { return {a.x - b.x, a.y - b.y}; }
inline P operator*(P a, double k) { return {a.x * k, a.y * k}; }
inline double len(P a) { return std::hypot(a.x, a.y); }
inline double dist(P a, P b) { return len(a - b); }
inline Mask bit(int s) { return (Mask)1 << s; }

// --- 설정 ---------------------------------------------------------------------
struct Config {
  std::map<std::string, std::string> kv;
  double num(const std::string& k, double d) const { auto i = kv.find(k); return i == kv.end() ? d : std::stod(i->second); }
  std::string str(const std::string& k, const std::string& d) const { auto i = kv.find(k); return i == kv.end() ? d : i->second; }
};

struct Limits { double v = 440, a = 2400; };

// --- 칸과 격자 ------------------------------------------------------------------
struct Grid {
  std::array<P, MN> node;
  std::array<P, NS> site;
  std::array<int, NS> siteNode;
  std::array<Mask, NS> near;  // 이 칸에 기물을 세우려면 비어 있어야 하는 칸. 자기 자신을 포함한다
  int ns = CELLS;              // 쓰고 있는 칸의 수. 96번부터는 칸에서 벗어난 기물의 시작 자리
  std::vector<std::pair<int, int>> slots{{0, 0}};  // 자석들의 위치(반칸 단위)
  std::vector<Mask> edge;     // edge[a*NN+b]: a에서 b로 곧장 갈 때 비어 있어야 하는 칸
  std::vector<int> corners;   // 네 칸이 만나는 모서리
  std::vector<int> turns;     // 꺾을 만한 격자점. 모든 기물이 칸에 있으면 모서리만으로 충분하다
  Grid() : edge(NN * NN) {
    for (int i = 0; i < NX; i++) for (int j = 0; j < NY; j++) node[i * NY + j] = {(i - 6) * HALF, j * HALF};
    for (int s = 0; s < 64; s++) site[s] = {(s / 8) * CELL, (s % 8) * CELL};
    for (int i = 0; i < 16; i++) {
      site[64 + i] = {-(2.0 + i / 8) * CELL, (i % 8) * CELL};
      site[80 + i] = {(9.0 + i / 8) * CELL, (i % 8) * CELL};
    }
    for (int s = 0; s < ns; s++) { siteNode[s] = nodeAt(site[s]); near[s] = bit(s); }
    for (int a = 0; a < NN; a++) for (int b = a; b < NN; b++) {
      Mask m = 0;
      for (int s = 0; s < ns; s++) if (segDist(site[s], node[a], node[b]) < CLEAR) m |= bit(s);
      edge[a * NN + b] = edge[b * NN + a] = m;
    }
    for (int i = 1; i < NX; i += 2) for (int j = 1; j < NY; j += 2) corners.push_back(i * NY + j);
    turns = corners;
  }

  // 칸에서 벗어난 기물들의 시작 자리를 등록한다. 자리마다 칸 번호 하나와, 자석 k를 그 밑에 맞출 때의
  // 기준점인 격자점 slotNode(s, k)가 생긴다.
  void setLoose(const std::vector<P>& places) {
    if (places.size() > NS - CELLS) throw std::runtime_error("칸에서 벗어난 기물이 너무 많습니다");
    if (places.empty() && ns == CELLS) return;
    ns = CELLS + (int)places.size();
    for (int s = 0; s < CELLS; s++) near[s] = bit(s);
    for (int s = CELLS; s < ns; s++) {
      site[s] = places[s - CELLS]; siteNode[s] = slotNode(s, 0); near[s] = bit(s);
      for (size_t k = 0; k < slots.size(); k++) node[slotNode(s, (int)k)] = site[s] - P{slots[k].first * HALF, slots[k].second * HALF};
      for (int q = 0; q < s; q++) if (dist(site[s], site[q]) < CLEAR) { near[s] |= bit(q); near[q] |= bit(s); }
    }
    Mask fixed = ((Mask)1 << CELLS) - 1;
    for (int a = 0; a < NN; a++) for (int b = a; b < NN; b++) {
      Mask m = edge[a * NN + b] & fixed;
      for (int s = CELLS; s < ns; s++) if (segDist(site[s], node[a], node[b]) < CLEAR) m |= bit(s);
      edge[a * NN + b] = edge[b * NN + a] = m;
    }
    // 흩어진 기물 사이의 틈은 모서리에 있지 않으므로 모든 격자점에서 꺾을 수 있게 한다.
    turns = corners;
    if (!places.empty()) { turns.clear(); for (int n = 0; n < NN; n++) turns.push_back(n); }
    lazy.assign(places.empty() ? 0 : MN * MN * slots.size(), 0); known.assign(lazy.size(), 0);
  }
  mutable std::vector<Mask> lazy;  // 덧붙인 격자점이 낀 구간은 처음 쓸 때 계산해 둔다
  mutable std::vector<char> known;
  int slotNode(int s, int k) const { return NN + (s - CELLS) * MAXSLOT + k; }
  // 기준점이 a에서 b로 곧장 갈 때 자석 k에 붙은 기물이 지나는 칸
  Mask sweep(int a, int b, int k) const {
    if (a < NN && b < NN) { int o = slots[k].first * NY + slots[k].second; return edge[(a + o) * NN + b + o]; }
    if (a > b) std::swap(a, b);
    size_t i = ((size_t)a * MN + b) * slots.size() + k;
    if (!known[i]) {
      P o{slots[k].first * HALF, slots[k].second * HALF}, p = node[a] + o, q = node[b] + o; Mask m = 0;
      for (int s = 0; s < ns; s++) if (segDist(site[s], p, q) < CLEAR) m |= bit(s);
      lazy[i] = m; known[i] = 1;
    }
    return lazy[i];
  }
  static int nodeAt(P p) { return (int)std::lround(p.x / HALF + 6) * NY + (int)std::lround(p.y / HALF); }
  static double segDist(P q, P a, P b) {
    P d = b - a; double l = d.x * d.x + d.y * d.y;
    double t = l > 0 ? std::clamp(((q.x - a.x) * d.x + (q.y - a.y) * d.y) / l, 0.0, 1.0) : 0.0;
    return dist(q, a + d * t);
  }
};
inline Grid& grid() { static Grid g; return g; }

// --- 궤적 ----------------------------------------------------------------------
struct Seg { char k; double t0, dt, p[7]; };  // 로그의 동작 조각과 같은 순서. t0은 궤적 시작 기준
inline P at(const Seg& g, double s) {
  s = std::clamp(s, 0.0, g.dt);
  if (g.k == 'L') { double d = g.p[4] * s + g.p[5] * s * s / 2; return {g.p[0] + g.p[2] * d, g.p[1] + g.p[3] * d}; }
  if (g.k == 'A') { double h = g.p[3] + g.p[4] * s; return {g.p[0] + g.p[2] * std::cos(h), g.p[1] + g.p[2] * std::sin(h)}; }
  return {g.p[0], g.p[1]};
}
struct Traj { std::vector<Seg> segs; double dur = 0; Mask swept = 0; };

inline double restTime(double d, Limits l) {  // 정지에서 정지까지 직선 d
  return d < l.v * l.v / l.a ? 2 * std::sqrt(d / l.a) : d / l.v + l.v / l.a;
}

// 정해진 양 끝 속도로 직선 L을 가장 빨리 달리는 조각들을 덧붙인다.
inline double emitLine(std::vector<Seg>* out, double t, P a, P u, double L, double v0, double v1, Limits l) {
  if (L <= 1e-12) return 0;
  double peak = std::min(l.v, std::sqrt(std::max(0.0, (2 * l.a * L + v0 * v0 + v1 * v1) / 2)));
  peak = std::max({peak, v0, v1});
  double t1 = (peak - v0) / l.a, t3 = (peak - v1) / l.a;
  double d1 = (v0 + peak) / 2 * t1, d3 = (v1 + peak) / 2 * t3, d2 = std::max(0.0, L - d1 - d3), t2 = d2 / peak;
  if (out) {
    auto add = [&](double dt, double from, double v, double acc) {
      if (dt > 1e-12) out->push_back({'L', t, dt, {a.x + u.x * from, a.y + u.y * from, u.x, u.y, v, acc}});
      t += dt;
    };
    add(t1, 0, v0, l.a); add(t2, d1, peak, 0); add(t3, L - d3, peak, -l.a);
  }
  return t1 + t2 + t3;
}

inline double arcDist(P q, P c, double r, double phi, double sweep) {
  P d = q - c; double h = std::atan2(d.y, d.x);
  double off = std::remainder(h - (phi + sweep / 2), 2 * PI);
  if (std::fabs(off) <= std::fabs(sweep) / 2) return std::fabs(len(d) - r);
  P e1{c.x + r * std::cos(phi), c.y + r * std::sin(phi)}, e2{c.x + r * std::cos(phi + sweep), c.y + r * std::sin(phi + sweep)};
  return std::min(dist(q, e1), dist(q, e2));
}

// 꺾은선을 따라가되 모서리를 원호로 둥글려, 구심 가속도 v^2/r이 한계 안에 있는 속도로 돈다.
// obstacles는 원호가 피해야 할 점들. 원호 위의 속력은 일정하므로 접선 가속도와 겹치지 않는다.
struct PathBuilder {
  double stopTime = 0;  // 원호를 넣을 수 없어 멈출 때 추가로 기다리는 시간
  bool blend = true;
  double cutoff = 3.0;
  // 멈춰 있다가 원호의 속력까지 올리려면 r/2만큼 곧게 달려야 한다. 칸에서 벗어난 기물은 꺾을 곳 바로 옆에
  // 있을 수 있으므로 이 값을 0.5로 두어 양 끝에 그만큼 남긴다.
  double endRun = 0;

  Traj build(const std::vector<P>& raw, Limits l, const std::vector<P>& obstacles, bool emit) const {
    std::vector<P> pts;
    for (P p : raw) {
      if (!pts.empty() && dist(pts.back(), p) < 1e-9) continue;
      if (pts.size() >= 2) {
        P a = pts.back() - pts[pts.size() - 2], b = p - pts.back();
        if (std::fabs(a.x * b.y - a.y * b.x) < 1e-9 * len(a) * len(b) && a.x * b.x + a.y * b.y > 0) pts.pop_back();
      }
      pts.push_back(p);
    }
    Traj out;
    int n = (int)pts.size();
    if (n < 2) return out;
    std::vector<double> L(n - 1), T(n, 0.0), R(n, 0.0), S(n, 0.0), V(n, 0.0);
    std::vector<P> U(n - 1), C(n);
    std::vector<double> phi(n, 0.0);
    for (int i = 0; i + 1 < n; i++) { L[i] = dist(pts[i], pts[i + 1]); U[i] = (pts[i + 1] - pts[i]) * (1 / L[i]); }
    double cap = l.v * l.v / l.a;
    if (blend) for (int pass = 0; pass < 2; pass++) for (int i = 1; i + 1 < n; i++) {
      double c = std::clamp(U[i - 1].x * U[i].x + U[i - 1].y * U[i].y, -1.0, 1.0), th = std::acos(c);
      double tn = std::tan(th / 2);
      if (th > PI - 1e-3) continue;
      double before = L[i - 1], after = L[i];
      if (i > 1) before = pass ? before - T[i - 1] : before / 2;
      if (i + 2 < n) after = pass ? after - T[i + 1] : after / 2;
      bool stopBefore = i == 1 || (pass && R[i - 1] == 0), stopAfter = i + 2 == n || (pass && R[i + 1] == 0);
      double r = std::min({cap, before / (tn + (stopBefore ? endRun : 0)), after / (tn + (stopAfter ? endRun : 0))});
      double cross = U[i - 1].x * U[i].y - U[i - 1].y * U[i].x, sgn = cross > 0 ? 1 : -1;
      for (; r >= cutoff; r *= 0.93) {
        if (pass && r <= R[i]) break;
        P e = pts[i] - U[i - 1] * (r * tn);
        P center{e.x - sgn * U[i - 1].y * r, e.y + sgn * U[i - 1].x * r};
        double f = std::atan2(e.y - center.y, e.x - center.x);
        bool ok = true;
        for (P q : obstacles) if (dist(q, pts[i]) < CLEAR + r * tn + 1 && arcDist(q, center, r, f, sgn * th) < CLEAR) { ok = false; break; }
        if (ok) { R[i] = r; T[i] = r * tn; C[i] = center; phi[i] = f; S[i] = sgn * th; break; }
      }
      V[i] = R[i] > 0 ? std::min(l.v, std::sqrt(l.a * R[i])) : 0;
    }
    std::vector<double> run(n - 1);
    for (int i = 0; i + 1 < n; i++) run[i] = std::max(0.0, L[i] - T[i] - T[i + 1]);
    for (int i = 1; i < n; i++) V[i] = std::min(V[i], std::sqrt(V[i - 1] * V[i - 1] + 2 * l.a * run[i - 1]));
    for (int i = n - 2; i >= 0; i--) V[i] = std::min(V[i], std::sqrt(V[i + 1] * V[i + 1] + 2 * l.a * run[i]));
    double t = 0;
    for (int i = 0; i + 1 < n; i++) {
      if (i > 0) {
        if (R[i] > 0 && V[i] > 1e-9) {
          double dt = R[i] * std::fabs(S[i]) / V[i];
          if (emit) {
            out.segs.push_back({'A', t, dt, {C[i].x, C[i].y, R[i], phi[i], (S[i] > 0 ? 1 : -1) * V[i] / R[i]}});
            for (int s = 0; s < grid().ns; s++) if (dist(grid().site[s], pts[i]) < 140 && arcDist(grid().site[s], C[i], R[i], phi[i], S[i]) < CLEAR) out.swept |= bit(s);
          }
          t += dt;
        } else t += stopTime;
      }
      t += emitLine(emit ? &out.segs : nullptr, t, pts[i] + U[i] * T[i], U[i], run[i], V[i], V[i + 1], l);
    }
    out.dur = t;
    return out;
  }
};

// --- 경로 탐색 -------------------------------------------------------------------
// 기물 사이를 지나는 Any-Angle A*. 보이는 격자점끼리 임의 각도로 곧장 잇는다(Lazy 없는 Theta*).
struct Router {
  double v = 440;
  static constexpr double GOOD = 1.1;  // 직선보다 이 배수 이내로 걸리는 길이 있으면 더 찾지 않는다(벗어난 기물이 있을 때만)
  double cornerCost = 0.02;  // 90도로 한 번 꺾을 때 잃는 시간의 어림. 실제 시간은 PathBuilder가 구한다

  // held: 나르고 있는 자석들. lo, hi: 기준점이 갈 수 있는 격자 범위
  bool route(int s, int g, const std::vector<int>& held, Mask blocked,
             std::pair<int, int> lo, std::pair<int, int> hi, std::vector<int>& out) const {
    const Grid& G = grid();
    auto free = [&](int a, int b) {
      for (int k : held) if (G.sweep(a, b, k) & blocked) return false;
      return true;
    };
    out.clear();
    if (free(s, g)) { out = {s, g}; return true; }
    thread_local std::vector<int> nodes;
    nodes.clear();
    auto inside = [&](int n) { int x = n / NY, y = n % NY; return x >= lo.first && x <= hi.first && y >= lo.second && y <= hi.second; };
    if (G.ns == CELLS) {
      for (int n : G.turns) if (inside(n)) nodes.push_back(n);
      return search(s, g, free, nodes, INF, out) < INF;
    }
    // 흩어진 기물 사이의 틈은 모서리에 있지 않다. 먼저 모서리만으로 길을 찾아 상한을 구하고, 그보다
    // 빠를 수 있는 격자점만 모두 써서 다시 찾는다.
    for (int n : G.corners) if (inside(n) && free(n, n)) nodes.push_back(n);
    double bound = search(s, g, free, nodes, INF, out);
    if (bound < GOOD * dist(G.node[s], G.node[g]) / v) return true;  // 거의 직선이다
    nodes.clear();
    for (int n : G.turns) if (n != g && inside(n) && (dist(G.node[s], G.node[n]) + dist(G.node[n], G.node[g])) / v < bound && free(n, n)) nodes.push_back(n);
    std::vector<int> better;
    if (search(s, g, free, nodes, bound, better) < bound) out = better;
    return !out.empty();
  }

 private:
  // nodes에서만 꺾는 가장 빠른 길과 그 비용. bound보다 빠른 길이 없으면 INF
  template <class F> double search(int s, int g, F free, std::vector<int>& nodes, double bound, std::vector<int>& out) const {
    const Grid& G = grid();
    thread_local std::array<double, MN> cost, ahead;
    thread_local std::array<int, MN> from;
    nodes.push_back(g);
    for (int n : nodes) { cost[n] = INF; ahead[n] = dist(G.node[n], G.node[g]) / v; }
    cost[s] = 0; from[s] = -1; cost[g] = bound;
    using Q = std::tuple<double, double, int>;
    std::priority_queue<Q, std::vector<Q>, std::greater<Q>> open;
    open.push({dist(G.node[s], G.node[g]) / v, 0, s});
    while (!open.empty()) {
      auto [f, c, n] = open.top(); open.pop();
      if (n == g) break;
      if (c > cost[n]) continue;
      P here = G.node[n];
      for (int m : nodes) {
        if (m == n) continue;
        double d = dist(here, G.node[m]), k = c + d / v, h = ahead[m];
        if (k >= cost[m] || k + h >= cost[g]) continue;
        if (from[n] >= 0) {
          P a = here - G.node[from[n]], b = G.node[m] - here;
          double th = std::acos(std::clamp((a.x * b.x + a.y * b.y) / (len(a) * d), -1.0, 1.0)) / (PI / 2);
          k += cornerCost * (0.2 + th * th) * (th > 1.05 ? 3 : 1);
        }
        if (k >= cost[m] || k + h >= cost[g]) continue;
        if (!free(n, m)) continue;
        cost[m] = k; from[m] = n;
        open.push({k + h, k, m});
      }
    }
    if (cost[g] >= bound) return INF;
    for (int n = g; n >= 0; n = from[n]) out.push_back(n);
    std::reverse(out.begin(), out.end());
    return cost[g];
  }
};

// --- 배정 ----------------------------------------------------------------------
inline std::vector<int> hungarian(const std::vector<std::vector<double>>& cost) {
  int n = (int)cost.size(), m = n ? (int)cost[0].size() : 0;
  std::vector<double> u(n + 1), v(m + 1);
  std::vector<int> p(m + 1), way(m + 1);
  for (int i = 1; i <= n; i++) {
    p[0] = i; int j0 = 0;
    std::vector<double> minv(m + 1, INF); std::vector<char> used(m + 1, 0);
    do {
      used[j0] = 1; int i0 = p[j0], j1 = 0; double delta = INF;
      for (int j = 1; j <= m; j++) if (!used[j]) {
        double c = cost[i0 - 1][j - 1] - u[i0] - v[j];
        if (c < minv[j]) { minv[j] = c; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (int j = 0; j <= m; j++) if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      j0 = j1;
    } while (p[j0]);
    do { int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  std::vector<int> ans(n);
  for (int j = 1; j <= m; j++) if (p[j]) ans[p[j] - 1] = j - 1;
  return ans;
}

// --- 국면 입출력 ------------------------------------------------------------------
struct Position { int seed; std::vector<int> loc; std::string type; std::vector<P> loose; };  // 기물마다 칸과 종류, 벗어난 자리의 좌표

inline int parseSite(const std::string& s) {
  if (s[0] == 'L') return CELLS + std::stoi(s.substr(1));
  if (s[0] == 'W' || s[0] == 'B') return (s[0] == 'W' ? 64 : 80) + std::stoi(s.substr(1));
  return (s[0] - 'a') * 8 + (s[1] - '1');
}
inline std::string siteName(int s) {
  if (s < 64) return std::string(1, char('a' + s / 8)) + char('1' + s % 8);
  char b[16]; std::snprintf(b, sizeof b, "%c%02d", s < 80 ? 'W' : s < CELLS ? 'B' : 'L', s < CELLS ? (s - 64) % 16 : s - CELLS); return b;
}
inline std::vector<Position> readPositions(std::istream& in) {  // seed 칸=기물 L00@x,y=기물 ...
  std::vector<Position> all; std::string line;
  while (std::getline(in, line)) {
    std::istringstream ls(line); Position p; if (!(ls >> p.seed)) continue;
    std::string w;
    while (ls >> w) {
      p.loc.push_back(parseSite(w.substr(0, w.find_first_of("=@")))); p.type += w.back();
      if (size_t at = w.find('@'); at != std::string::npos) {  // L00부터 차례로 나온다
        size_t comma = w.find(','); p.loose.push_back({std::stod(w.substr(at + 1, comma - at - 1)), std::stod(w.substr(comma + 1))});
        if (p.loc.back() != CELLS + (int)p.loose.size() - 1) throw std::runtime_error("벗어난 자리의 번호가 차례대로가 아닙니다");
      }
    }
    all.push_back(p);
  }
  return all;
}
inline bool isWhite(char c) { return c < 'a'; }
inline char homePiece(int s) {  // 초기 배치에서 이 칸의 기물. 없으면 0
  if (s >= 64) return 0;
  int f = s / 8, r = s % 8; const char* back = "RNBQKBNR";
  if (r == 0) return back[f]; if (r == 1) return 'P'; if (r == 6) return 'p'; if (r == 7) return (char)std::tolower(back[f]);
  return 0;
}

// 기물마다 목적지를 정한다. cost(기물 번호, 칸)은 옮기는 데 드는 시간의 어림이다.
template <class F> std::vector<int> assignTargets(const Position& pos, F cost) {
  std::vector<int> dst(pos.loc.size());
  for (int white = 0; white < 2; white++) {
    std::vector<int> who, sites;
    for (int i = 0; i < (int)pos.loc.size(); i++) if (isWhite(pos.type[i]) == (bool)white) who.push_back(i);
    for (int s = 0; s < 64; s++) if (homePiece(s) && isWhite(homePiece(s)) == (bool)white) sites.push_back(s);
    for (int i = 0; i < 16; i++) sites.push_back((white ? 64 : 80) + i);
    std::vector<std::vector<double>> c(who.size(), std::vector<double>(sites.size()));
    for (size_t i = 0; i < who.size(); i++) for (size_t j = 0; j < sites.size(); j++) {
      char want = homePiece(sites[j]);
      c[i][j] = want && want != pos.type[who[i]] ? 1e6 : (pos.loc[who[i]] == sites[j] ? 0 : cost(who[i], sites[j])) - (want ? 1e4 : 0);
    }
    auto a = hungarian(c);
    for (size_t i = 0; i < who.size(); i++) dst[who[i]] = sites[a[i]];
  }
  return dst;
}

// --- 로그 ----------------------------------------------------------------------
inline void num(std::string& o, double v) { char b[40]; std::snprintf(b, sizeof b, "%.7f", v); char* e = b + std::strlen(b); while (e > b && e[-1] == '0') *--e = 0; if (e > b && e[-1] == '.') *--e = 0; if (!std::strcmp(b, "-0")) std::strcpy(b, "0"); o += b; }
inline void writeSegs(std::string& o, const std::vector<Seg>& segs) {
  o += "[";
  for (size_t i = 0; i < segs.size(); i++) {
    const Seg& g = segs[i]; int n = g.k == 'L' ? 6 : g.k == 'A' ? 5 : 4;
    o += i ? ",[\"" : "[\""; o += g.k; o += "\","; num(o, g.t0); o += ","; num(o, g.dt);
    for (int k = 0; k < n; k++) { o += ","; num(o, g.p[k]); }
    o += "]";
  }
  o += "]";
}
struct Carry { int actuator, slot; char piece; int src, dst; double lift0, lift1, lower0, lower1; };
inline std::string header(const std::string& key, const Position& pos) {
  std::string o = "{\"candidate\":\"" + key + "\",\"seed\":" + std::to_string(pos.seed) + ",\"initial\":{";
  for (size_t i = 0; i < pos.loc.size(); i++) { if (i) o += ","; o += "\"" + siteName(pos.loc[i]) + "\":\"" + pos.type[i] + "\""; }
  return o + "}";
}
inline void writeCarries(std::string& o, const std::vector<Carry>& cs) {
  o += ",\"carries\":[";
  for (size_t i = 0; i < cs.size(); i++) {
    const Carry& c = cs[i]; if (i) o += ",";
    o += "{\"actuator\":" + std::to_string(c.actuator) + ",\"slot\":" + std::to_string(c.slot) + ",\"piece\":\"" + c.piece + "\",\"src\":\"" + siteName(c.src) + "\",\"dst\":\"" + siteName(c.dst) + "\",\"lift\":[";
    num(o, c.lift0); o += ","; num(o, c.lift1); o += "],\"lower\":["; num(o, c.lower0); o += ","; num(o, c.lower1); o += "]}";
  }
  o += "]";
}
