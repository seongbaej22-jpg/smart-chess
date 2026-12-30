// 기물이 칸의 중심에 있지 않을 때의 코일 어레이(후보 C).
//
// coil.hpp는 칸 중심만 잇는 길을 쓰므로 벗어난 기물을 다룰 수 없다. 여기서는 코일이 있는 반칸
// 격자점을 모두 쓰고, 한 박자(tick)를 반칸 스텝 한 번으로 잡는다. 벗어난 기물은 반칸 안에 있는
// 코일로 끌려오는 스텝부터 시작한다. 움직이는 기물은 다른 모든 기물과 55mm 이상 떨어져야 한다.
//
// 모든 스텝은 걸리는 시간과 가감속 모양이 같아서, 같은 박자에 움직이는 두 기물의 상대 운동은
// 직선이다. 그래서 충돌은 원점과 상대 선분 사이의 거리로 정확히 판정한다.
#pragma once
#include "coil.hpp"

class LooseCoilPlanner {
 public:
  static constexpr int T = 160, START = NN;  // START는 끌려오기 전의 자리
  static constexpr double APART = CELL - 1e-6;

  LooseCoilPlanner(const CoilSpec& s, const CoilOptions& o) : S(s), O(o) {
    const int vx[5] = {0, 1, -1, 0, 0}, vy[5] = {0, 0, 0, 1, -1};
    for (int n = 0; n < NN; n++) for (int m = 0; m < 5; m++) {
      int x = n / NY + vx[m], y = n % NY + vy[m]; to[n][m] = x < 0 || x >= NX || y < 0 || y >= NY ? -1 : x * NY + y;
    }
    for (int m = 0; m < 5; m++) step[m] = {vx[m] * HALF, vy[m] * HALF};
    for (int a = 0; a < 5; a++) for (int dx = -3; dx <= 3; dx++) for (int dy = -3; dy <= 3; dy++) for (int b = 0; b < 5; b++) {
      P r{dx * HALF, dy * HALF};
      if (Grid::segDist({0, 0}, r, r + step[b] - step[a]) < APART) clash[a].push_back({(int8_t)dx, (int8_t)dy, (int8_t)b});
    }
  }

  std::string solve(const std::string& key, const Position& p, double* seconds) {
    pos = &p; rng.seed(1000003ull * p.seed + 17); int n = (int)p.loc.size();
    grid().setLoose(p.loose);
    if (n > 64) throw std::runtime_error("기물이 너무 많습니다");
    Solution cur;
    cur.dst = assignTargets(p, [&](int i, int s) { return steps(home(i), grid().site[s]) + 0.5; });
    cur.key.assign(n, 0);
    for (int i = 0; i < n; i++) cur.key[i] = depth(cur.dst[i]) * 12 - steps(home(i), grid().site[cur.dst[i]]) * 0.3;
    decode(cur);
    Solution best = cur;
    for (int it = 0; it < O.iters || ((best.cost >= INF || best.hot) && it < O.iters + 400); it++) {
      double temp = O.startTemp * std::pow(O.endTemp / O.startTemp, std::min(1.0, it / (double)std::max(1, O.iters)));
      Solution next = cur;
      if (uni() < 0.3) {
        for (int tries = 0; tries < 30; tries++) {
          int a = pick(n), b = pick(n);
          if (a == b || p.type[a] != p.type[b] || (next.dst[a] >= 64 && next.dst[b] >= 64)) continue;
          std::swap(next.dst[a], next.dst[b]); std::swap(next.key[a], next.key[b]); break;
        }
      } else for (int k = 1 + pick(3); k > 0; k--) {
        int a = pick(n);
        if (uni() < 0.5) next.key[a] += std::normal_distribution<double>(0, 6)(rng); else std::swap(next.key[a], next.key[pick(n)]);
      }
      decode(next);
      if (next.cost >= INF && cur.cost < INF) continue;
      if (next.cost <= cur.cost || uni() < std::exp((cur.cost - next.cost) / temp)) { cur = next; if (cur.cost < best.cost) best = cur; }
    }
    decode(best);
    if (best.cost >= INF || best.hot) throw std::runtime_error("국면 " + std::to_string(p.seed) + ": 계획을 세우지 못했습니다");
    *seconds = best.ticks * tick();
    return write(key);
  }
  std::string stats() const {
    int most = 0, moves = 0; for (int t = 0; t < T; t++) { most = std::max(most, busy[t]); moves += busy[t]; }
    return "evac=" + std::to_string(evacs) + " steps=" + std::to_string(moves) + " coils=" + std::to_string(most);
  }

 private:
  struct Solution { std::vector<int> dst; std::vector<double> key; double cost = INF; int ticks = 0, hot = 0; };  // hot: 발열 한도를 넘겨 켠 횟수
  struct Clash { int8_t dx, dy, m; };
  CoilSpec S; CoilOptions O; const Position* pos = nullptr; std::mt19937_64 rng;
  int to[NN][5]; P step[5]; std::vector<Clash> clash[5];
  uint8_t forbid[T][NN][5];               // 이 박자에 이 격자점에서 이 동작을 못 하게 하는 기물 수
  int busy[T];                            // 이 박자에 켜는 코일 수
  std::vector<std::array<int16_t, T + 1>> path;  // 기물마다 박자가 시작할 때의 자리
  int evacs = 0;
  std::vector<int> waitFor;               // 길을 비켜 준 기물은 이 기물이 지나갈 때까지 돌아가지 않는다

  double tick() const { return S.move + S.settle; }
  double uni() { return std::uniform_real_distribution<double>(0, 1)(rng); }
  int pick(int n) { return (int)(uni() * n); }
  P home(int i) const { return grid().site[pos->loc[i]]; }
  P where(int i, int node) const { return node == START ? home(i) : grid().node[node]; }
  int first(int i) const { return pos->loc[i] < CELLS ? grid().siteNode[pos->loc[i]] : START; }
  static double steps(P a, P b) { return (std::fabs(a.x - b.x) + std::fabs(a.y - b.y)) / HALF; }
  static int depth(int s) { return s >= 64 ? ((s - 64) % 16 >= 8 ? 0 : 1) : (s % 8 == 0 || s % 8 == 7) ? 0 : 1; }  // 안쪽부터 채운다

  // 기물 i가 박자 t에 a에서 b로 움직이는 동안(같으면 멈춰 있는 동안) 다른 기물이 못 하는 동작을 더하거나 뺀다
  void mark(int t, int i, int a, int b, int amount) {
    if (a != START) {
      int m = 0; if (a != b) while (to[a][m] != b) m++;
      for (auto [dx, dy, o] : clash[m]) { int x = a / NY + dx, y = a % NY + dy; if (x >= 0 && x < NX && y >= 0 && y < NY) forbid[t][x * NY + y][o] += amount; }
      return;
    }
    for (auto [n, o] : around(i, b)) forbid[t][n][o] += amount;
  }
  std::map<std::pair<int, int>, std::vector<std::pair<int, int>>> aroundCache; const Position* cached = nullptr;
  const std::vector<std::pair<int, int>>& around(int i, int b) {
    if (cached != pos) { aroundCache.clear(); cached = pos; }
    auto [it, fresh] = aroundCache.try_emplace({i, b});
    if (fresh) {
      P p = home(i), v = where(i, b) - p;
      for (int n = 0; n < NN; n++) if (dist(grid().node[n], p) < 3.1 * CELL) for (int m = 0; m < 5; m++) {
        P r = grid().node[n] - p; if (Grid::segDist({0, 0}, r, r + step[m] - v) < APART) it->second.push_back({n, m});
      }
    }
    return it->second;
  }
  void markAll(int i, int from, int amount) { for (int t = from; t < T; t++) mark(t, i, path[i][t], path[i][t + 1], amount); }

  // 벗어난 기물 i가 박자 t에 node로 끌려올 수 있는가(node가 START면 그 자리에 더 있을 수 있는가)
  bool clearFor(int i, int t, int node) const {
    P p = home(i), v = where(i, node) - p;
    for (int j = 0; j < (int)path.size(); j++) if (j != i) {
      P q = where(j, path[j][t]), w = where(j, path[j][t + 1]) - q, r = q - p;
      if (std::fabs(r.x) > 3 * CELL || std::fabs(r.y) > 3 * CELL) continue;
      if (Grid::segDist({0, 0}, r, r + w - v) < APART) return false;
    }
    return true;
  }
  std::vector<int> captures(int i) const {
    std::vector<int> out; for (int n = 0; n < NN; n++) if (dist(grid().node[n], home(i)) <= HALF) out.push_back(n); return out;
  }

  // i를 표에서 지운 상태에서 t0 박자부터 움직여 goal에 가장 일찍 도착하는 길. 찾으면 path[i]에 적는다
  bool search(int i, int t0, int goal, int& arrival) {
    int settled = t0; for (int t = T - 1; t >= t0; t--) if (forbid[t][goal][0]) { settled = t + 1; break; }
    if (settled >= T) return false;
    static thread_local int16_t parent[T + 1][NN + 1]; static thread_local uint8_t seen[T + 1][NN + 1];
    static thread_local std::vector<int> touched; for (int x : touched) seen[x / (NN + 1)][x % (NN + 1)] = 0; touched.clear();
    auto h = [&](int n) { return n == START ? (int)std::ceil(steps(home(i), grid().node[goal]) / 2) : std::abs(n / NY - goal / NY) + std::abs(n % NY - goal % NY); };
    using Q = std::tuple<int, int, int, int>;  // 예상 도착, 움직인 횟수, 박자, 자리
    std::priority_queue<Q, std::vector<Q>, std::greater<Q>> open; int from = path[i][t0];
    std::vector<int> pulls; if (from == START) pulls = captures(i);
    open.push({t0 + h(from), 0, t0, from});
    while (!open.empty()) {
      auto [f, moves, t, c] = open.top(); open.pop();
      if (seen[t][c] == 2) continue;
      if (!seen[t][c]) touched.push_back(t * (NN + 1) + c);
      seen[t][c] = 2;
      if (c == goal && t >= settled) {
        for (int k = t, at = c; k > t0; k--) { path[i][k] = (int16_t)at; at = parent[k][at]; }
        for (int k = t; k <= T; k++) path[i][k] = (int16_t)goal;
        arrival = t; return true;
      }
      if (t + 1 >= T || f > t0 + 200) continue;
      auto relax = [&](int d) {
        if (seen[t + 1][d]) return;
        touched.push_back((t + 1) * (NN + 1) + d); seen[t + 1][d] = 1; parent[t + 1][d] = (int16_t)c;
        open.push({t + 1 + h(d), moves + (d != c), t + 1, d});
      };
      if (c == START) {
        if (clearFor(i, t, START)) relax(START);
        if (busy[t] < S.capacity) for (int d : pulls) if (clearFor(i, t, d)) relax(d);
        continue;
      }
      for (int m = 0; m < 5; m++) { int d = to[c][m]; if (d >= 0 && !forbid[t][c][m] && (!m || busy[t] < S.capacity)) relax(d); }
    }
    return false;
  }
  // 기물 i를 t0 박자부터 goal로 옮긴다. 안 되면 아무것도 바꾸지 않는다
  bool move(int i, int t0, int goal, int& arrival) {
    // 마지막 박자만 지워서 길이 있는지 먼저 본다. 대부분의 실패는 여기서 걸러진다
    mark(T - 1, i, path[i][T - 1], path[i][T], -1);
    bool ok = reachable(i, goal);
    mark(T - 1, i, path[i][T - 1], path[i][T], 1);
    if (!ok) return false;
    markAll(i, t0, -1);
    ok = search(i, t0, goal, arrival);
    if (ok) for (int t = t0; t < arrival; t++) busy[t] += path[i][t] != path[i][t + 1];
    markAll(i, t0, 1);
    return ok;
  }

  // 모든 계획이 끝난 뒤의 배치에서 i가 goal까지 갈 수 있는가. i는 표에서 지워져 있어야 한다
  bool reachable(int i, int goal) const {
    if (forbid[T - 1][goal][0]) return false;
    std::array<char, NN> seen{}; std::vector<int> stack; int from = path[i][T];
    if (from == START) { for (int d : captures(i)) if (clearFor(i, T - 1, d)) { seen[d] = 1; stack.push_back(d); } }
    else { seen[from] = 1; stack.push_back(from); }
    while (!stack.empty()) {
      int c = stack.back(); stack.pop_back(); if (c == goal) return true;
      for (int m = 1; m < 5; m++) { int d = to[c][m]; if (d >= 0 && !seen[d] && !forbid[T - 1][c][m]) { seen[d] = 1; stack.push_back(d); } }
    }
    return false;
  }

  void decode(Solution& sol) {
    int n = (int)sol.dst.size(); std::memset(forbid, 0, sizeof forbid); std::memset(busy, 0, sizeof busy); evacs = 0;
    path.assign(n, {}); std::vector<int> ready(n, 0), order;
    for (int i = 0; i < n; i++) { path[i].fill((int16_t)first(i)); if (pos->loc[i] != sol.dst[i]) order.push_back(i); }
    for (int i = 0; i < n; i++) markAll(i, 0, 1);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return sol.key[a] < sol.key[b]; });
    int last = 0; double total = 0; sol.cost = INF; waitFor.assign(n, -1);
    int guard = 0;
    while (!order.empty()) {
      if (++guard > 200) return;
      bool any = false;
      for (size_t k = 0; k < order.size() && !any; k++) {
        int i = order[k], arrive = 0;
        if (waitFor[i] >= 0 || !move(i, ready[i], grid().siteNode[sol.dst[i]], arrive)) continue;
        ready[i] = arrive; last = std::max(last, arrive); total += arrive;
        order.erase(order.begin() + k); std::replace(waitFor.begin(), waitFor.end(), i, -1); any = true;
      }
      if (any) continue;
      if (evacuate(sol, order, ready)) continue;
      if (std::all_of(waitFor.begin(), waitFor.end(), [](int w) { return w < 0; })) return;
      std::fill(waitFor.begin(), waitFor.end(), -1);
    }
    int cells = 0; for (int t = 0; t < T; t++) cells += busy[t];
    std::array<int, NN> used{}; int over = 0;
    for (int i = 0; i < n; i++) for (int t = 0; t < last; t++) if (path[i][t] != path[i][t + 1]) over += ++used[path[i][t + 1]] > S.uses;
    sol.hot = over; sol.ticks = last; sol.cost = last + 0.02 * total / n + 0.002 * cells + 10 * over;
  }

  using Set = uint64_t;
  // 마지막 배치에서 격자점마다, 동작마다 그 동작을 막는 기물들
  void blockers(std::vector<std::array<Set, 5>>& out) const {
    out.assign(NN, {});
    for (int j = 0; j < (int)path.size(); j++) {
      P q = where(j, path[j][T]);
      for (int c = 0; c < NN; c++) if (dist(grid().node[c], q) < 2 * CELL) for (int m = 0; m < 5; m++)
        if (Grid::segDist(q, grid().node[c], grid().node[c] + step[m]) < APART) out[c][m] |= (Set)1 << j;
    }
  }
  bool evacuate(const Solution& sol, std::vector<int>& order, std::vector<int>& ready) {
    std::vector<std::array<Set, 5>> block; blockers(block);
    for (int i : std::vector<int>(order)) {
      Set self = (Set)1 << i, fixed = 0;
      for (int tries = 0; tries < 8; tries++) {
        // 기물을 비켜 세울 수 있다고 치고 찾은 가장 싼 길
        std::array<double, NN> cost; cost.fill(INF); std::array<int, NN> prev; prev.fill(-1);
        std::vector<Set> met(NN, 0);
        using Q = std::pair<double, int>; std::priority_queue<Q, std::vector<Q>, std::greater<Q>> open;
        auto price = [&](Set s) { return 6.0 * __builtin_popcountll(s & ~fixed) + 80.0 * __builtin_popcountll(s & fixed); };
        int from = path[i][T], goal = grid().siteNode[sol.dst[i]];
        for (int d : from == START ? captures(i) : std::vector<int>{from}) {
          Set s = 0; if (from == START) for (int j = 0; j < (int)path.size(); j++) if (j != i && Grid::segDist(where(j, path[j][T]), home(i), grid().node[d]) < APART) s |= (Set)1 << j;
          met[d] = s; cost[d] = 1 + price(s); open.push({cost[d], d});
        }
        while (!open.empty()) {
          auto [k, c] = open.top(); open.pop(); if (k > cost[c]) continue;
          for (int m = 1; m < 5; m++) {
            int d = to[c][m]; if (d < 0) continue;
            Set s = block[c][m] & ~self, extra = s & ~met[c]; double w = k + 1 + price(extra);
            if (w < cost[d] - 1e-9) { cost[d] = w; prev[d] = c; met[d] = met[c] | s; open.push({w, d}); }
          }
        }
        if (cost[goal] >= INF) break;
        std::vector<P> line; for (int c = goal; c >= 0; c = prev[c]) line.push_back(grid().node[c]);
        line.push_back(where(i, from)); std::reverse(line.begin(), line.end());
        Set left = met[goal] & ~fixed; if (!left) break;
        // 길을 따라가며 먼저 만나는 기물부터 비켜 세운다
        std::vector<std::pair<int, int>> meets;
        for (int j = 0; j < (int)path.size(); j++) if (left >> j & 1) {
          size_t k = 0; while (k + 1 < line.size() && Grid::segDist(where(j, path[j][T]), line[k], line[k + 1]) >= APART) k++;
          meets.push_back({(int)k, j});
        }
        std::sort(meets.begin(), meets.end());
        for (auto [k, j] : meets) { if (moveAside(sol, order, ready, i, j, line)) return true; fixed |= (Set)1 << j; }
      }
    }
    return false;
  }
  bool moveAside(const Solution& sol, std::vector<int>& order, std::vector<int>& ready, int i, int j, const std::vector<P>& line) {
    std::vector<std::pair<double, int>> spots; P at = where(j, path[j][T]);
    mark(T - 1, j, path[j][T - 1], path[j][T], -1);
    for (int s = 0; s < NN; s++) if (!forbid[T - 1][s][0]) {
      P q = grid().node[s]; bool off = true;
      for (size_t k = 0; k + 1 < line.size() && off; k++) off = Grid::segDist(q, line[k], line[k + 1]) >= APART;
      if (!off) continue;
      double cost = steps(at, q) + 0.7 * steps(q, grid().site[sol.dst[j]]);
      for (int k : order) if (k != j && dist(grid().site[sol.dst[k]], q) < APART) cost += 6;
      spots.push_back({cost + 0.001 * s, s});
    }
    mark(T - 1, j, path[j][T - 1], path[j][T], 1);
    std::sort(spots.begin(), spots.end());
    for (size_t s = 0; s < spots.size() && s < 12; s++) {
      int arrive = 0; if (!move(j, ready[j], spots[s].second, arrive)) continue;
      ready[j] = arrive; evacs++; waitFor[j] = i;
      auto drop = [&](int x) { order.erase(std::remove(order.begin(), order.end(), x), order.end()); };
      drop(j); order.push_back(j); drop(i); order.insert(order.begin(), i);  // 길을 연 기물이 먼저 지나간다
      return true;
    }
    return false;
  }

  // 비켜섰다가 다시 움직인 기물도 처음 자리에서 마지막 자리까지를 운반 하나로 적는다.
  std::string write(const std::string& key) const {
    std::string o = header(key, *pos) + ",\"actuators\":[", coils = ",\"coils\":[", carry = ",\"carries\":["; bool firstCoil = true; int id = 0;
    std::map<int, int> siteAt; for (int s = 0; s < CELLS; s++) siteAt[grid().siteNode[s]] = s;
    for (int i = 0; i < (int)path.size(); i++) {
      std::vector<Seg> segs; double t0 = -1, t1 = 0;
      for (int t = 0; t < T; t++) if (path[i][t] != path[i][t + 1]) {
        P a = where(i, path[i][t]), b = where(i, path[i][t + 1]); double L = dist(a, b), s = t * tick(), h = S.move / 2, accel = 4 * L / (S.move * S.move);
        P u = L > 1e-9 ? (b - a) * (1 / L) : P{1, 0}, mid = a + u * (L / 2);
        segs.push_back({'L', s, h, {a.x, a.y, u.x, u.y, 0, accel}}); segs.push_back({'L', s + h, h, {mid.x, mid.y, u.x, u.y, accel * h, -accel}});
        coils += firstCoil ? "[" : ",["; firstCoil = false; num(coils, b.x); coils += ","; num(coils, b.y); coils += ","; num(coils, s); coils += ","; num(coils, s + tick()); coils += "]";
        if (t0 < 0) t0 = s;
        t1 = s + tick();
      }
      if (segs.empty()) continue;
      o += id ? "," : ""; carry += id ? "," : "";
      P a = home(i); o += "{\"start\":["; num(o, a.x); o += ","; num(o, a.y); o += "],\"segments\":"; writeSegs(o, segs); o += "}";
      carry += "{\"actuator\":" + std::to_string(id++) + ",\"slot\":0,\"piece\":\"" + pos->type[i] + "\",\"src\":\"" + siteName(pos->loc[i]) + "\",\"dst\":\"" + siteName(siteAt.at(path[i][T])) + "\",\"lift\":[";
      num(carry, t0); carry += ","; num(carry, t0); carry += "],\"lower\":["; num(carry, t1); carry += ","; num(carry, t1); carry += "]}";
    }
    return o + "]" + carry + "]" + coils + "]}";
  }
};
