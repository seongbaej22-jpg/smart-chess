// 판 밑의 코일 격자가 여러 기물을 동시에 한 칸씩 끌어 옮기는 구조(후보 C).
//
// 움직이는 기물은 다른 모든 기물과 한 칸(55mm) 이상 떨어져야 하므로, 칸 중심을 잇는 가로세로
// 길만 쓸 수 있고 빈칸이 있어야 지나간다. 한 박자(tick)는 한 칸, 즉 반칸 스텝 두 번이다.
// 한 박자에 켤 수 있는 코일 수만큼만 동시에 움직인다.
//
// 기물마다 우선순위를 매겨 차례로 Space-Time A*를 돌린다. 아직 계획하지 않은 기물은 제자리에
// 멈춘 장애물로 본다. 모두 막히면 길목의 기물을 잠시 비켜 세운다. 우선순위와 목적지 교환을
// 담금질로 탐색한다.
#pragma once
#include "common.hpp"

struct CoilSpec { int capacity = 8; double move = 0.25, settle = 0.06; int uses = 1000; };  // uses: 코일 하나를 켤 수 있는 횟수(발열 한도)
struct CoilOptions { int iters = 0; double startTemp = 1.0, endTemp = 0.05; };

class CoilPlanner {
 public:
  static constexpr int CX = 14, CY = 8, NC = CX * CY, T = 200;

  CoilPlanner(const CoilSpec& s, const CoilOptions& o) : S(s), O(o) {
    const int vx[5] = {0, 1, -1, 0, 0}, vy[5] = {0, 0, 0, 1, -1};
    for (int c = 0; c < NC; c++) {
      for (int m = 0; m < 5; m++) { int x = c / CY + vx[m], y = c % CY + vy[m]; to[c][m] = x < 0 || x >= CX || y < 0 || y >= CY ? -1 : x * CY + y; }
      for (int dx = -2; dx <= 2; dx++) for (int dy = -2; dy <= 2; dy++) {
        int x = c / CY + dx, y = c % CY + dy;
        if ((dx || dy) && x >= 0 && x < CX && y >= 0 && y < CY) near[c].push_back({(int16_t)(x * CY + y), (int16_t)((dx + 2) * 5 + dy + 2)});
      }
    }
    for (int dx = -2; dx <= 2; dx++) for (int dy = -2; dy <= 2; dy++) for (int a = 0; a < 5; a++) {
      unsigned bad = 0;
      for (int b = 0; b < 5; b++) {
        P r{(double)dx, (double)dy}, v{(double)vx[b] - vx[a], (double)vy[b] - vy[a]};
        if (Grid::segDist({0, 0}, r, r + v) < 1 - 1e-6) bad |= 1u << b;
      }
      clash[(dx + 2) * 5 + dy + 2][a] = bad;
    }
    for (int s = 0; s < CELLS; s++) { P p = grid().site[s]; cellOf[s] = ((int)std::lround(p.x / CELL) + 3) * CY + (int)std::lround(p.y / CELL); }
  }

  std::string solve(const std::string& key, const Position& p, double* seconds) {
    pos = &p; rng.seed(1000003ull * p.seed + 17); int n = (int)p.loc.size();
    Solution cur;
    cur.dst = assignTargets(p, [&](int i, int s) { return manhattan(cellOf[p.loc[i]], cellOf[s]) + 0.5; });
    cur.key.assign(n, 0);
    for (int i = 0; i < n; i++) cur.key[i] = depth(cur.dst[i]) * 6 - manhattan(cellOf[p.loc[i]], cellOf[cur.dst[i]]) * 0.3;
    decode(cur);
    Solution best = cur;
    for (int it = 0; it < O.iters; it++) {
      double temp = O.startTemp * std::pow(O.endTemp / O.startTemp, it / (double)O.iters);
      Solution next = cur;
      if (uni() < 0.3) {
        for (int tries = 0; tries < 30; tries++) {
          int a = pick(n), b = pick(n);
          if (a == b || p.type[a] != p.type[b] || (next.dst[a] >= 64 && next.dst[b] >= 64) || (p.loc[a] == next.dst[a] && p.loc[b] == next.dst[b] && uni() < 0.7)) continue;
          std::swap(next.dst[a], next.dst[b]); std::swap(next.key[a], next.key[b]); break;
        }
      } else for (int k = 1 + pick(3); k > 0; k--) {
        int a = pick(n);
        if (uni() < 0.5) next.key[a] += std::normal_distribution<double>(0, 3)(rng); else std::swap(next.key[a], next.key[pick(n)]);
      }
      decode(next);
      if (next.cost >= INF) continue;
      if (next.cost <= cur.cost || uni() < std::exp((cur.cost - next.cost) / temp)) { cur = next; if (cur.cost < best.cost) best = cur; }
    }
    decode(best);
    if (best.cost >= INF) throw std::runtime_error("국면 " + std::to_string(p.seed) + ": 계획을 세우지 못했습니다");
    *seconds = best.ticks * tick();
    return write(key);
  }
  std::string stats() const {
    int most = 0, moves = 0; for (int t = 0; t < T; t++) { most = std::max(most, (int)busy[t]); moves += busy[t]; }
    return "evac=" + std::to_string(evacs) + " cells=" + std::to_string(moves) + " coils=" + std::to_string(most) + " trips=" + std::to_string(trips.size());
  }

 private:
  struct Solution { std::vector<int> dst; std::vector<double> key; double cost = INF; int ticks = 0; };
  struct Trip { int piece, from, to, start; std::vector<int8_t> moves; };  // start 박자부터의 이동(0은 기다림)
  CoilSpec S; CoilOptions O; const Position* pos = nullptr; std::mt19937_64 rng;
  int to[NC][5], cellOf[CELLS]; std::vector<std::pair<int16_t, int16_t>> near[NC]; unsigned clash[25][5];
  uint8_t who[T][NC];  // 그 박자에 칸을 차지한 기물의 동작 + 1. 0이면 비어 있다
  int busy[T];         // 그 박자에 움직이는 기물 수
  std::vector<Trip> trips; int evacs = 0;
  std::vector<int> waitFor;  // 길을 비켜 준 기물은 이 기물이 지나갈 때까지 돌아가지 않는다

  double tick() const { return 2 * (S.move + S.settle); }
  double uni() { return std::uniform_real_distribution<double>(0, 1)(rng); }
  int pick(int n) { return (int)(uni() * n); }
  static int manhattan(int a, int b) { return std::abs(a / CY - b / CY) + std::abs(a % CY - b % CY); }
  static int depth(int s) { return s >= 64 ? ((s - 64) % 16 >= 8 ? 0 : 1) : (s % 8 == 0 || s % 8 == 7) ? 0 : 1; }  // 안쪽부터 채운다

  bool allowed(int t, int c, int m) const {
    for (auto [n, rel] : near[c]) if (who[t][n] && (clash[rel][m] >> (who[t][n] - 1) & 1)) return false;
    return true;
  }

  // from에서 t0 박자부터 출발할 수 있는 기물의 가장 이른 도착 경로
  bool search(int from, int t0, int goal, Trip& out) {
    if (to[goal][0] < 0) return false;
    int settled = t0;  // 이 박자부터는 goal에 계속 멈춰 있어도 안전하다
    for (int t = T - 1; t >= t0; t--) if (who[t][goal] || !allowed(t, goal, 0)) { settled = t + 1; break; }
    if (settled >= T) return false;
    static thread_local int16_t parent[T][NC]; static thread_local uint8_t seen[T][NC];
    static thread_local std::vector<int> touched; for (int x : touched) seen[x / NC][x % NC] = 0; touched.clear();
    using Q = std::tuple<int, int, int, int>;  // 예상 도착, 움직인 칸 수, 박자, 칸
    std::priority_queue<Q, std::vector<Q>, std::greater<Q>> open;
    open.push({t0 + manhattan(from, goal), 0, t0, from}); parent[t0][from] = -1;
    while (!open.empty()) {
      auto [f, cells, t, c] = open.top(); open.pop();
      if (seen[t][c] == 2) continue;
      if (!seen[t][c]) touched.push_back(t * NC + c);
      seen[t][c] = 2;
      if (c == goal && t >= settled) {
        out.from = from; out.to = goal; out.start = t0; out.moves.clear();
        for (int k = t, at = c; k > t0; k--) { int m = parent[k][at]; out.moves.push_back((int8_t)m); at = to[at][m == 0 ? 0 : m % 2 ? m + 1 : m - 1]; }
        std::reverse(out.moves.begin(), out.moves.end());
        return true;
      }
      if (t + 1 >= T || f > t0 + 120) continue;
      for (int m = 0; m < 5; m++) {
        int d = to[c][m]; if (d < 0 || seen[t + 1][d] == 2) continue;
        if (m && busy[t] >= S.capacity) continue;
        if (!allowed(t, c, m)) continue;
        if (!seen[t + 1][d]) { touched.push_back((t + 1) * NC + d); seen[t + 1][d] = 1; parent[t + 1][d] = (int16_t)m; }
        else continue;
        open.push({t + 1 + manhattan(d, goal), cells + (m > 0), t + 1, d});
      }
    }
    return false;
  }

  void place(const Trip& trip, int& arrival) {
    int c = trip.from, t = trip.start;
    for (int k = t; k < T; k++) who[k][c] = 0;
    for (int8_t m : trip.moves) { who[t][c] = (uint8_t)(m + 1); busy[t] += m > 0; c = to[c][(int)m]; t++; }
    for (int k = t; k < T; k++) who[k][c] = 1;
    arrival = t;
  }
  void lift(int c, int t0) { for (int k = t0; k < T; k++) who[k][c] = 0; }
  void drop(int c, int t0) { for (int k = t0; k < T; k++) who[k][c] = 1; }

  // 다른 기물을 통과할 수 있다고 치고 찾은 가장 싼 길에서, 목적지에 가장 가까운 걸림돌
  std::vector<int> blockers(int from, int goal, const std::vector<int>& at, int self, const std::vector<char>& fixed) const {
    std::array<double, NC> cost; cost.fill(INF); std::array<int, NC> prev; prev.fill(-1); std::array<int, NC> holder; holder.fill(-1);
    for (int i = 0; i < (int)at.size(); i++) if (i != self) holder[at[i]] = i;
    using Q = std::pair<double, int>; std::priority_queue<Q, std::vector<Q>, std::greater<Q>> open; cost[from] = 0; open.push({0, from});
    while (!open.empty()) {
      auto [d, c] = open.top(); open.pop(); if (d > cost[c]) continue;
      for (int m = 1; m < 5; m++) { int e = to[c][m]; if (e < 0) continue; double k = d + 1 + (holder[e] < 0 ? 0 : fixed[holder[e]] ? 60 : 4); if (k < cost[e]) { cost[e] = k; prev[e] = c; open.push({k, e}); } }
    }
    std::vector<int> out; for (int c = goal; c >= 0; c = prev[c]) out.push_back(c);
    return out;
  }

  void decode(Solution& sol) {
    int n = (int)sol.dst.size(); std::memset(who, 0, sizeof who); std::memset(busy, 0, sizeof busy); trips.clear(); evacs = 0;
    std::vector<int> at(n), ready(n, 0), order; for (int i = 0; i < n; i++) { at[i] = cellOf[pos->loc[i]]; drop(at[i], 0); if (pos->loc[i] != sol.dst[i]) order.push_back(i); }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return sol.key[a] < sol.key[b]; });
    int last = 0; double total = 0; sol.cost = INF; waitFor.assign(n, -1);
    int guard = 0;
    while (!order.empty()) {
      if (++guard > 150) return;
      bool any = false;
      for (size_t k = 0; k < order.size(); k++) {
        int i = order[k], goal = cellOf[sol.dst[i]];
        if (waitFor[i] >= 0 || who[T - 1][goal] || !reachable(at[i], goal)) continue;
        lift(at[i], ready[i]); Trip trip; trip.piece = i;
        if (!search(at[i], ready[i], goal, trip)) { drop(at[i], ready[i]); continue; }
        int arrive; place(trip, arrive); trips.push_back(trip); at[i] = goal; ready[i] = arrive; last = std::max(last, arrive); total += arrive;
        order.erase(order.begin() + k); std::replace(waitFor.begin(), waitFor.end(), i, -1); any = true; break;
      }
      if (any) continue;
      if (evacuate(sol, order, at, ready)) continue;
      if (std::all_of(waitFor.begin(), waitFor.end(), [](int w) { return w < 0; })) return;
      std::fill(waitFor.begin(), waitFor.end(), -1);
    }
    int cells = 0; for (int t = 0; t < T; t++) cells += busy[t];
    sol.ticks = last; sol.cost = last + 0.02 * total / n + 0.003 * cells;
  }

  // 마지막 박자의 배치에서 빈칸만 지나 닿을 수 있는가
  bool reachable(int from, int goal) const {
    std::array<char, NC> seen{}; int stack[NC], top = 0; stack[top++] = from; seen[from] = 1;
    while (top) { int c = stack[--top]; if (c == goal) return true; for (int m = 1; m < 5; m++) { int d = to[c][m]; if (d >= 0 && !seen[d] && !who[T - 1][d]) { seen[d] = 1; stack[top++] = d; } } }
    return false;
  }

  bool evacuate(Solution& sol, std::vector<int>& order, std::vector<int>& at, std::vector<int>& ready) {
    int n = (int)at.size();
    for (int i : order) {
      std::vector<char> fixed(n, 0);  // 비켜날 곳이 없다고 확인된 기물. 다음 길은 이들을 돌아간다
      for (int tries = 0; tries < 8; tries++) {
        auto path = blockers(at[i], cellOf[sol.dst[i]], at, i, fixed);  // 목적지부터 거꾸로
        std::array<char, NC> avoid{}; for (int c : path) avoid[c] = 1;
        bool changed = false;
        for (auto c = path.rbegin(); c != path.rend(); ++c) for (int j = 0; j < n; j++) if (j != i && at[j] == *c) {
          if (moveAside(sol, order, at, ready, i, j, avoid)) return true;
          if (!fixed[j]) fixed[j] = changed = true;
        }
        if (!changed) break;
      }
    }
    return false;
  }

  // i의 길을 막은 j를 길 밖의 가까운 빈칸으로 옮긴다
  bool moveAside(const Solution& sol, std::vector<int>& order, std::vector<int>& at, std::vector<int>& ready, int i, int j, const std::array<char, NC>& avoid) {
    std::vector<std::pair<double, int>> spots;
    for (int s = 0; s < NC; s++) if (!who[T - 1][s] && !avoid[s] && reachable(at[j], s)) {
      double cost = manhattan(at[j], s) + 0.7 * manhattan(s, cellOf[sol.dst[j]]);
      for (int k : order) if (cellOf[sol.dst[k]] == s) cost += 3;
      spots.push_back({cost + 0.01 * s, s});
    }
    std::sort(spots.begin(), spots.end());
    for (size_t s = 0; s < spots.size() && s < 4; s++) {
      lift(at[j], ready[j]); Trip trip; trip.piece = j;
      if (!search(at[j], ready[j], spots[s].second, trip)) { drop(at[j], ready[j]); continue; }
      int arrive; place(trip, arrive); trips.push_back(trip); at[j] = spots[s].second; ready[j] = arrive; evacs++; waitFor[j] = i;
      auto drop = [&](int x) { order.erase(std::remove(order.begin(), order.end(), x), order.end()); };
      drop(j); order.push_back(j); drop(i); order.insert(order.begin(), i);  // 길을 연 기물이 먼저 지나간다
      return true;
    }
    return false;
  }

  std::string write(const std::string& key) const {
    std::string o = header(key, *pos) + ",\"actuators\":[", coils = ",\"coils\":[", carry = ",\"carries\":[";
    double period = S.move + S.settle, accel = 4 * HALF / (S.move * S.move); bool first = true, firstCoil = true;
    std::array<int, NC> siteAt; siteAt.fill(-1); for (int s = 0; s < CELLS; s++) siteAt[cellOf[s]] = s;
    // 대피소가 아닌 빈 열(판과 대피소 사이)에 잠시 세운 기물은 이어지는 이동과 합쳐 하나의 운반으로 적는다.
    std::vector<Trip> merged; std::map<int, int> open;
    for (const Trip& trip : trips) {
      if (auto it = open.find(trip.piece); it != open.end()) {
        Trip& m = merged[it->second]; while ((int)m.moves.size() < trip.start - m.start) m.moves.push_back(0);
        m.moves.insert(m.moves.end(), trip.moves.begin(), trip.moves.end()); m.to = trip.to; open.erase(it);
        if (siteAt[m.to] < 0) open[trip.piece] = (int)(&m - merged.data());
        continue;
      }
      merged.push_back(trip); if (siteAt[trip.to] < 0) open[trip.piece] = (int)merged.size() - 1;
    }
    int id = 0;
    for (const Trip& trip : merged) {
      std::vector<Seg> segs; int c = trip.from; double t0 = -1, t1 = 0;
      for (size_t k = 0; k < trip.moves.size(); k++) {
        int m = trip.moves[k]; if (!m) continue;
        P a = cell(c), b = cell(to[c][m]), u = (b - a) * (1 / CELL); double t = (trip.start + (double)k) * tick();
        if (t0 < 0) t0 = t;
        for (int half = 0; half < 2; half++) {
          P q = a + u * (half * HALF), mid = q + u * (HALF / 2), end = q + u * HALF; double s = t + half * period, h = S.move / 2;
          segs.push_back({'L', s, h, {q.x, q.y, u.x, u.y, 0, accel}}); segs.push_back({'L', s + h, h, {mid.x, mid.y, u.x, u.y, accel * h, -accel}});
          coils += firstCoil ? "[" : ",["; firstCoil = false; num(coils, end.x); coils += ","; num(coils, end.y); coils += ","; num(coils, s); coils += ","; num(coils, s + period); coils += "]";
        }
        t1 = t + tick(); c = to[c][m];
      }
      o += first ? "" : ","; carry += first ? "" : ","; first = false;
      P a = cell(trip.from); o += "{\"start\":["; num(o, a.x); o += ","; num(o, a.y); o += "],\"segments\":"; writeSegs(o, segs); o += "}";
      carry += "{\"actuator\":" + std::to_string(id++) + ",\"slot\":0,\"piece\":\"" + pos->type[trip.piece] + "\",\"src\":\"" + siteName(siteAt[trip.from]) + "\",\"dst\":\"" + siteName(siteAt[trip.to]) + "\",\"lift\":[";
      num(carry, t0); carry += ","; num(carry, t0); carry += "],\"lower\":["; num(carry, t1); carry += ","; num(carry, t1); carry += "]}";
    }
    return o + "]" + carry + "]" + coils + "]}";
  }
  static P cell(int c) { return {(c / CY - 3) * CELL, (c % CY) * CELL}; }
};
