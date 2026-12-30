// 여러 구동기가 기물을 나눠 옮기는 후보들의 공통 계획기.
//
// 가장 먼저 한가해지는 구동기부터 '낭비 시간'(빈손 이동 + 기다림 + 우회)이 가장 적은 운반을 맡긴다.
// 구동기끼리 부딪히지 않는 시간표를 만드는 일은 후보마다 달라 evaluate()와 commit()에 맡긴다.
// 어느 시점에든 모든 구동기가 정해진 동작만 마치고 멈춰도 안전하게 유지하므로 교착이 생기지 않는다.
//
// 이 규칙을 해독기로 삼아 담금질로 해를 개선한다. 해는 기물마다의 목적지, 구동기별 가중치, 그리고
// '이 기물 다음에는 저 기물'이라는 연결로 나타낸다.
#pragma once
#include "common.hpp"

struct FleetSpec {
  int heads = 2;
  double lift = 0.10;
  std::vector<std::pair<int, int>> slots{{0, 0}};  // 구동기 하나에 달린 자석들의 위치(칸 단위)
  std::vector<P> home;
  Limits carry{440, 2400}, freeMove{600, 2500};
  // 브릿지
  int axis = 1;  // 레일 방향. 0이면 X, 1이면 Y
  double gap = 80;
  // 로봇
  double bodyGap = 43, turnSpeed = 12.6, turnAccel = 100, turnSettle = 0.08;
};

struct FleetOptions {
  int iters = 0;            // 담금질 횟수
  bool blend = true;        // 모서리를 원호로 돌기
  double cornerCost = 0.02;
  double liftCost = 0.55;   // 매칭에서 기물 하나를 더 옮기는 데 드는 시간의 어림(승강 + 빈손 이동)
  double handoffCost = 0.6; // 매칭에서 중간에 한 번 내려놓는 비용
  double pushCost = 0.5;    // 다른 구동기를 비켜 세운 시간에 매기는 가중치
  double startTemp = 0.15, endTemp = 0.01;
  int evalTop = 5;          // 해독할 때 실제 경로까지 계산해 볼 후보 수
  bool swaps = true;        // 같은 기물끼리 목적지를 맞바꾸는 이웃
  double look = 0.3;        // 내려놓은 자리에서 다음 기물까지의 거리를 미리 보는 비중
  double linkBonus = 0.6;   // 연결된 기물을 이어서 옮길 때 깎아 주는 낭비 시간
  int batch = 1;            // 한 번에 묶을 기물 수의 상한
  int batchNear = 8;
};

class Fleet {
 public:
  static constexpr double DT = 0.01;
  static constexpr int MAXK = 12000, MAXH = 6;

  Fleet(const FleetSpec& s, const FleetOptions& o) : S(s), O(o) {
    B.blend = O.blend; R.v = S.carry.v; R.cornerCost = O.blend ? O.cornerCost : 0.18;
    for (auto [x, y] : S.slots) offs.push_back({2 * x, 2 * y});
    grid().slots = offs;
    for (int d2 = 0; d2 < (int)freeT.size(); d2++) {
      freeT[d2] = restTime(std::sqrt((double)d2) * HALF, S.freeMove);
      carryT[d2] = restTime(std::sqrt((double)d2) * HALF, S.carry);
    }
  }
  virtual ~Fleet() = default;

  struct Solution {
    double makespan = INF, cost = INF;
    std::vector<int> dst;                         // 기물마다 목적지
    std::vector<std::array<float, MAXH>> bias;    // 구동기별 가중치(초). 작을수록 먼저 맡는다
    std::vector<int> link;                        // 이 기물을 내려놓은 구동기가 이어서 맡을 기물
  };

  std::string solve(const std::string& key, const Position& p, double* seconds) {
    pos = &p; cache.clear(); known.clear(); noRoute.clear(); rng.seed(1000003ull * p.seed + 17);
    int n = (int)p.loc.size();
    if (!p.loose.empty() || grid().ns > CELLS) { grid().setLoose(p.loose); computeReach(); B.endRun = p.loose.empty() ? 0 : 0.5; }
    Solution cur;
    cur.dst = assignTargets(p, [&](int i, int s) { return siteCarry(p.loc[i], s) + O.liftCost + O.handoffCost * (hops(p.loc[i], s) - 1); });
    cur.bias.assign(n, {}); cur.link.assign(n, -1);
    if (!decode(cur, false)) throw std::runtime_error("국면 " + std::to_string(p.seed) + ": 첫 계획을 세우지 못했습니다");
    Solution best = cur;
    for (int it = 0; it < O.iters; it++) {
      double temp = O.startTemp * std::pow(O.endTemp / O.startTemp, it / (double)O.iters);
      Solution next = cur;
      if (!mutate(next) || !decode(next, false)) continue;
      if (next.cost <= cur.cost || uni() < std::exp((cur.cost - next.cost) / temp)) {
        cur = std::move(next);
        if (cur.cost < best.cost) best = cur;
      }
    }
    if (!decode(best, true)) throw std::runtime_error("국면 " + std::to_string(p.seed) + ": 계획을 세우지 못했습니다");
    *seconds = best.makespan;
    timeCarry = timeFree = 0;
    for (int h = 0; h < S.heads; h++) for (const Seg& g : H[h].segs) {
      bool loaded = false; for (const Carry& c : carries) loaded |= c.actuator == h && g.t0 >= c.lift1 - 1e-6 && g.t0 < c.lower0 - 1e-6;
      (loaded ? timeCarry : timeFree) += g.dt;
    }
    std::string o = header(key, p) + ",\"actuators\":[";
    for (int h = 0; h < S.heads; h++) {
      if (h) o += ",";
      o += "{\"start\":["; num(o, S.home[h].x); o += ","; num(o, S.home[h].y); o += "]" + extra(h) + ",\"segments\":"; writeSegs(o, H[h].segs); o += "}";
    }
    o += "]"; writeCarries(o, carries); o += ",\"coils\":[]}";
    return o;
  }

  std::string stats() const {
    char b[256];
    std::snprintf(b, sizeof b, "handoff=%d evac=%d push=%d batch=%d moves=%d carry=%.3f free=%.3f", handoffs, evacs, pushes, batches, (int)carries.size(), timeCarry, timeFree);
    return b;
  }

 protected:
  struct Window { Mask swept; double from, to; };  // 이 시간 동안 비어 있어야 하는 칸
  struct Unit {
    P pos; double idle; int last;
    std::vector<Window> windows;  // 마지막으로 맡긴 운반이 지나는 칸
    std::vector<Seg> segs;
  };
  struct Ev { int piece, slot, site; bool pick; };
  struct Leg { Traj t; double start = 0; bool loaded = false; };
  struct Job {
    std::vector<Ev> ev;
    double waste = INF, end = 0, bias = 0, push = 0;
    std::vector<Leg> legs; std::vector<double> evAt;
    std::vector<std::array<double, 4>> yields;
    int kind = 0;  // 0 최종, 1 중간에 내려놓기, 2 순환을 풀기 위한 대피
  };

  // job의 시간표를 만들고 낭비 시간을 채운다. bound보다 나을 수 없으면 false를 돌려줘도 된다.
  virtual bool evaluate(int h, Job& job, double nominal, double bound) = 0;
  virtual void commit(int h, Job& job, bool emit) = 0;
  virtual void resetUnits() {}
  virtual int refNode(int h, int s, int slot) const = 0;  // 자석을 칸 s에 맞출 때 구동기의 격자점. 못 가면 -1
  virtual std::string extra(int) const { return ""; }

  FleetSpec S; FleetOptions O; PathBuilder B; Router R;
  std::vector<std::pair<int, int>> offs;
  std::array<double, 27 * 27 + 15 * 15 + 1> freeT, carryT;
  const Position* pos = nullptr;
  Unit H[MAXH];
  std::vector<int> loc; std::vector<Carry> carries;
  struct Occ { double from, to; };
  std::array<std::vector<Occ>, NS> occ;  // 칸마다 기물이 있는 시간
  Mask fin = 0;                          // 맡긴 운반이 모두 끝났을 때 차 있는 칸
  std::vector<int> recent;               // 최근에 상태가 바뀐 칸
  std::mt19937_64 rng;
  int handoffs = 0, evacs = 0, pushes = 0, batches = 0;
  double timeCarry = 0, timeFree = 0;

  double uni() { return std::uniform_real_distribution<double>(0, 1)(rng); }
  int pick(int n) { return (int)(uni() * n); }
  double freeTime(int a, int b) const { return a < NN && b < NN ? freeT[d2(a, b)] : restTime(dist(grid().node[a], grid().node[b]), S.freeMove); }
  double carryTime(int a, int b) const { return a < NN && b < NN ? carryT[d2(a, b)] : restTime(dist(grid().node[a], grid().node[b]), S.carry); }
  static int d2(int a, int b) { int x = a / NY - b / NY, y = a % NY - b % NY; return x * x + y * y; }
  double siteCarry(int a, int b) const { return a < CELLS && b < CELLS ? carryT[d2(grid().siteNode[a], grid().siteNode[b])] : restTime(dist(grid().site[a], grid().site[b]), S.carry); }

  // --- 닿는 범위 ---
  bool can[MAXH][NS][4];         // 자석 k로 이 칸에 닿는가
  std::vector<char> directly;    // [h][s][d] 자석 하나로 s에서 d까지 한 번에 나를 수 있는가
  std::vector<int> legCount;     // [s][d] 중간에 내려놓는 것까지 포함해 최소 몇 번 날라야 하는가
  bool direct(int h, int s, int d) const { return directly[(h * NS + s) * NS + d]; }
  int hops(int s, int d) const { return legCount[s * NS + d]; }
  void computeReach() {
    const int ns = grid().ns;
    directly.assign(S.heads * NS * NS, 0); legCount.assign(NS * NS, 9);
    for (int h = 0; h < S.heads; h++) for (int s = 0; s < ns; s++) for (size_t k = 0; k < offs.size(); k++) can[h][s][k] = refNode(h, s, (int)k) >= 0;
    for (int h = 0; h < S.heads; h++) for (int s = 0; s < ns; s++) for (int d = 0; d < ns; d++) for (size_t k = 0; k < offs.size(); k++)
      if (can[h][s][k] && can[h][d][k]) { directly[(h * NS + s) * NS + d] = 1; legCount[s * NS + d] = 1; }
    for (int level = 2; level <= 4; level++) for (int s = 0; s < ns; s++) for (int d = 0; d < ns; d++) if (hops(s, d) > level)
      for (int c = 0; c < 64; c++) if (hops(s, c) == 1 && hops(c, d) == level - 1) { legCount[s * NS + d] = level; break; }
  }

  // --- 담금질의 이웃 ---
  bool mutate(Solution& s) {
    const auto& at = pos->loc; int n = (int)at.size(); double r = uni();
    std::vector<int> todo; for (int i = 0; i < n; i++) if (at[i] != s.dst[i]) todo.push_back(i);
    if (todo.empty()) return false;
    if (O.swaps && r < 0.2) {
      for (int tries = 0; tries < 30; tries++) {
        int a = todo[pick((int)todo.size())], b = pick(n);
        if (a == b || pos->type[a] != pos->type[b] || (s.dst[a] >= 64 && s.dst[b] >= 64 && uni() < 0.7)) continue;
        std::swap(s.dst[a], s.dst[b]);
        return true;
      }
      return false;
    }
    for (int k = 1 + pick(2); k > 0; k--) {
      int a = todo[pick((int)todo.size())];
      if (r < 0.6) {
        float amount = (float)std::normal_distribution<double>(0, 0.5)(rng);
        if (uni() < 0.5) s.bias[a][pick(S.heads)] += amount; else for (int j = 0; j < S.heads; j++) s.bias[a][j] += amount;
        if (uni() < 0.1) s.bias[a] = {};
      } else {
        if (uni() < 0.25) { s.link[a] = -1; continue; }
        double nearest = INF;
        for (int x : todo) if (x != a) { double d = dist(grid().site[s.dst[a]], grid().site[at[x]]) * (0.3 + uni()); if (d < nearest) { nearest = d; s.link[a] = x; } }
      }
    }
    return true;
  }

  void reset() {
    loc = pos->loc; carries.clear(); fin = 0; recent.clear();
    for (auto& o : occ) o.clear();
    for (int s : loc) { fin |= bit(s); occ[s].push_back({-INF, INF}); }
    for (int h = 0; h < S.heads; h++) { H[h].pos = S.home[h]; H[h].idle = 0; H[h].last = -1; H[h].windows.clear(); H[h].segs.clear(); }
    handoffs = evacs = pushes = batches = 0;
    resetUnits();
  }

  // [t0, t1] 사이 한 번이라도 차 있는 칸
  Mask blockedDuring(double t0, double t1) const {
    Mask m = fin;
    for (int s : recent) {
      bool b = false;
      for (const Occ& o : occ[s]) b |= o.from < t1 - 1e-9 && o.to > t0 + 1e-9;
      if (b) m |= bit(s); else m &= ~bit(s);
    }
    return m;
  }

  bool decode(Solution& sol, bool emit) {
    reset();
    const std::vector<int>& dst = sol.dst; int n = (int)loc.size();
    std::vector<char> pending(n, 0); int left = 0;
    for (int i = 0; i < n; i++) if (loc[i] != dst[i]) { pending[i] = 1; left++; }
    double finish = 0;
    int guard = 0;
    while (left) {
      if (++guard > 600) return false;
      int h = 0; for (int j = 1; j < S.heads; j++) if (H[j].idle < H[h].idle - 1e-12) h = j;
      Job best;
      pickJob(h, sol, pending, false, best);
      if (best.waste >= INF) {
        // 지금은 할 일이 없다. 다른 헤드의 동작이 끝날 때까지 기다린다.
        double later = INF;
        for (int j = 0; j < S.heads; j++) if (H[j].idle > H[h].idle + 1e-9) later = std::min(later, H[j].idle);
        if (later < INF) { H[h].idle = later; continue; }
        // 모두 같은 시각에 멈춰 있다. 다른 헤드라도 할 수 있는 일, 없으면 임시 대피로 순환을 푼다.
        int who = -1;
        for (int j = 0; j < S.heads; j++) { Job b; pickJob(j, sol, pending, false, b); if (b.waste + b.bias < best.waste + best.bias) { best = b; who = j; } }
        if (who < 0) for (int j = 0; j < S.heads; j++) { Job b; pickJob(j, sol, pending, true, b); if (b.waste + b.bias < best.waste + best.bias) { best = b; who = j; } }
        // 벗어난 기물에 둘러싸여 갈 길이 없는 경우. 순환이 아니어도 아무 기물이나 빈칸으로 옮겨 길을 연다.
        if (who < 0 && grid().ns > CELLS) for (int j = 0; j < S.heads; j++) { Job b; pickJob(j, sol, pending, true, b, true); if (b.waste + b.bias < best.waste + best.bias) { best = b; who = j; } }
        if (who < 0) return false;
        h = who;
      }
      commit(h, best, emit);
      finish = std::max(finish, best.end);
      for (const Ev& e : best.ev) if (!e.pick && e.site == dst[e.piece]) { pending[e.piece] = 0; left--; }
    }
    double idle = 0; for (int h = 0; h < S.heads; h++) idle += H[h].idle;
    sol.makespan = finish; sol.cost = finish + 0.05 * idle / S.heads;
    return true;
  }

  std::vector<std::vector<int>> ranks;
  // i를 d에 내려놓은 뒤 가장 가까운 다음 기물까지의 빈손 시간
  double nextPick(int i, int d, const Solution& sol, const std::vector<char>& pending) const {
    double t = 1.0; const Grid& G = grid(); int from = G.siteNode[d];
    for (int j = 0; j < (int)loc.size(); j++) if (j != i && pending[j] && !(fin & G.near[sol.dst[j]] & ~bit(loc[i])))
      t = std::min(t, loc[j] < CELLS ? freeT[d2(from, G.siteNode[loc[j]])] : restTime(dist(G.site[d], G.site[loc[j]]), S.freeMove));
    return t;
  }
  void pickJob(int h, const Solution& sol, const std::vector<char>& pending, bool evacuate, Job& best, bool any = false) {
    int n = (int)loc.size();
    struct Cand { double lb; int p, d, kind; double bias; };
    thread_local std::vector<Cand> cands; cands.clear();
    Mask reserved = fin;
    for (int i = 0; i < n; i++) if (pending[i]) reserved |= bit(sol.dst[i]);
    for (int j = 0; j < S.heads; j++) if (j != h) for (const Window& w : H[j].windows) if (w.to > H[h].idle) reserved |= w.swept;
    for (int i = 0; i < n; i++) if (pending[i]) {
      int d = sol.dst[i], kind = 0;
      if (evacuate) {
        if (!any && !inCycle(i, sol, pending)) continue;
        d = nearestCell(h, i, d, reserved, true); kind = 2;
        if (d < 0) continue;
      } else if (direct(h, loc[i], d)) {
        if (fin & grid().near[d] & ~bit(loc[i])) continue;
      } else {
        if (hops(loc[i], d) <= 1) continue;
        d = nearestCell(h, i, d, reserved); kind = 1;
        if (d < 0) continue;
      }
      double lb = INF; P q = grid().site[loc[i]];
      for (size_t k = 0; k < offs.size(); k++) if (can[h][loc[i]][k] && can[h][d][k])
        lb = std::min(lb, restTime(dist(H[h].pos, q - P{offs[k].first * HALF, offs[k].second * HALF}), S.freeMove));
      double bias = sol.bias[i][h];
      if (H[h].last >= 0 && sol.link[H[h].last] == i) bias -= O.linkBonus;
      if (O.look > 0 && lb < INF) bias += O.look * nextPick(i, d, sol, pending);
      if (lb < INF) cands.push_back({lb + bias, i, d, kind, bias});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.lb < b.lb; });
    int evaluated = 0;
    for (const Cand& c : cands) {
      if (c.lb >= best.waste + best.bias) break;
      if (evaluated >= O.evalTop) break;
      for (size_t k = 0; k < offs.size(); k++) if (can[h][loc[c.p]][k] && can[h][c.d][k]) {
        Job j; j.ev = {{c.p, (int)k, loc[c.p], true}, {c.p, (int)k, c.d, false}}; j.kind = c.kind; j.bias = c.bias;
        double nominal = siteCarry(loc[c.p], c.d) + 2 * S.lift;
        if (evaluate(h, j, nominal, best.waste + best.bias - j.bias) && j.waste + j.bias < best.waste + best.bias) best = j;
      }
      evaluated++;
    }
    if (O.batch > 1 && best.waste < INF && !evacuate) {
      std::vector<std::array<int, 3>> pool;  // 묶을 수 있는 기물, 도착 칸, 종류
      std::vector<double> biases;
      for (const Cand& c : cands) { pool.push_back({c.p, c.d, c.kind}); biases.push_back(c.bias); }
      extend(h, best, pool, biases);
    }
  }

  // 좋은 묶음을 찾을 때까지 기물을 하나씩 끼워 넣는다. 직선 거리로 어림해 좋은 것부터 실제로 계산한다.
  void extend(int h, Job& best, const std::vector<std::array<int, 3>>& pool, const std::vector<double>& biases) {
    struct Option { double lb, nominal; int c, k, i, j; };
    thread_local std::vector<Option> options;
    for (int round = 1; round < O.batch; round++) {
      options.clear();
      int m = (int)best.ev.size(); Mask used = 0;
      double nominalBase = 0; int node[16], opens[16];
      if (m > 14) return;
      for (int e = 0; e < m; e++) {
        const Ev& ev = best.ev[e]; node[e] = refNode(h, ev.site, ev.slot); opens[e] = -1;
        if (!ev.pick) { used |= bit(ev.site); for (int f = 0; f < e; f++) if (best.ev[f].piece == ev.piece) { nominalBase += siteCarry(best.ev[f].site, ev.site) + 2 * S.lift; opens[e] = f; } }
      }
      double enough = best.waste + best.bias;
      for (int c = 0; c < (int)pool.size(); c++) {
        auto [p, d, kind] = pool[c];
        bool has = false; for (const Ev& e : best.ev) has |= e.piece == p;
        if (has || (used & bit(d))) continue;
        double nominal = nominalBase + siteCarry(loc[p], d) + 2 * S.lift, bias = best.bias + biases[c];
        for (int k = 0; k < (int)offs.size(); k++) if (can[h][loc[p]][k] && can[h][d][k]) {
          int from = refNode(h, loc[p], k), to = refNode(h, d, k);
          double toFrom = restTime(dist(H[h].pos, grid().node[from]), S.freeMove), toFirst = restTime(dist(H[h].pos, grid().node[node[0]]), S.freeMove);
          for (int i = 0; i < m; i++) for (int j = i; j <= m; j++) {
            if (j == i && i == 0) continue;  // 겹치지 않는 운반은 따로 하는 것과 같다
            bool clash = false;
            for (int e = 0; e < m; e++) if (opens[e] >= 0 && best.ev[e].slot == k && !(j <= opens[e] || i > e)) clash = true;
            if (clash) continue;
            double t = 0; int at = -1, held = 0;
            auto visit = [&](int n, bool picks) {
              if (at < 0) t = (n == from && i == 0 ? toFrom : toFirst) + S.lift;
              else if (n != at) t += (held ? carryTime(at, n) : freeTime(at, n)) + S.lift;
              held += picks ? 1 : -1; at = n;
            };
            for (int e = 0; e <= m; e++) {
              if (e == i) visit(from, true);
              if (e == j) visit(to, false);
              if (e < m) visit(node[e], best.ev[e].pick);
            }
            double lb = t - nominal + bias;
            if (lb < enough) options.push_back({lb, nominal, c, k, i, j});
          }
        }
      }
      int keep = std::min<int>((int)options.size(), O.batchNear);
      std::partial_sort(options.begin(), options.begin() + keep, options.end(), [](const Option& a, const Option& b) { return a.lb < b.lb; });
      Job improved; double score = enough; bool found = false;
      for (int o = 0; o < keep && options[o].lb < score; o++) {
        const Option& x = options[o]; auto [p, d, kind] = pool[x.c];
        Job job; job.kind = std::max(best.kind, kind); job.bias = best.bias + biases[x.c];
        for (int e = 0; e <= m; e++) {
          if (e == x.i) job.ev.push_back({p, x.k, loc[p], true});
          if (e == x.j) job.ev.push_back({p, x.k, d, false});
          if (e < m) job.ev.push_back(best.ev[e]);
        }
        if (evaluate(h, job, x.nominal, score - job.bias) && job.waste + job.bias < score) { score = job.waste + job.bias; improved = std::move(job); found = true; }
      }
      if (!found) return;
      best = std::move(improved);
    }
  }

  bool inCycle(int i, const Solution& sol, const std::vector<char>& pending) const {
    if (grid().ns > CELLS) {  // 목적지 하나를 여러 기물이 걸쳐 막을 수 있다
      std::vector<int> stack{i}; std::vector<char> seen(loc.size(), 0);
      while (!stack.empty()) {
        int x = stack.back(); stack.pop_back();
        for (int j = 0; j < (int)loc.size(); j++) if (j != x && (grid().near[sol.dst[x]] & bit(loc[j]))) {
          if (j == i) return true;
          if (pending[j] && !seen[j]) { seen[j] = 1; stack.push_back(j); }
        }
      }
      return false;
    }
    int cur = i;
    for (int steps = 0; steps < 40; steps++) {
      int d = sol.dst[cur], who = -1;
      for (int j = 0; j < (int)loc.size(); j++) if (loc[j] == d) who = j;
      if (who < 0 || !pending[who]) return false;
      if (who == i) return true;
      cur = who;
    }
    return false;
  }

  // 중간에 내려놓을 빈칸. 거기서 어느 헤드든 한 번에 마무리할 수 있는 칸 가운데 돌아가는 거리가 짧은 곳
  int nearestCell(int h, int i, int final, Mask reserved, bool any = false) const {
    double bestCost = INF; int found = -1; P a = grid().site[loc[i]], b = grid().site[final];
    if (loc[i] >= CELLS) reserved &= ~bit(loc[i]);
    for (int s = 0; s < 64; s++) {
      if ((reserved & grid().near[s]) || !direct(h, loc[i], s) || (!any && hops(s, final) >= hops(loc[i], final))) continue;
      double c = dist(a, grid().site[s]) + dist(grid().site[s], b);
      if (c < bestCost - 1e-9) { bestCost = c; found = s; }
    }
    return found;
  }

  // --- 경로 ---
  struct RouteKey {
    int ends, kind; Mask near;
    bool operator==(const RouteKey& o) const { return ends == o.ends && kind == o.kind && near == o.near; }
  };
  struct RouteHash {
    size_t operator()(const RouteKey& k) const {
      uint64_t x = (uint64_t)k.near * 0x9E3779B97F4A7C15ull ^ (uint64_t)(k.near >> 64) * 0xC2B2AE3D27D4EB4Full ^ ((uint64_t)k.ends << 20 | k.kind) * 0x165667B19E3779F9ull;
      return x ^ x >> 29;
    }
  };
  std::unordered_map<RouteKey, Traj, RouteHash> cache;
  std::unordered_map<RouteKey, std::vector<Traj>, RouteHash> known;
  std::unordered_set<RouteKey, RouteHash> noRoute;
  static Mask boxMask(int a, int b, const std::vector<std::pair<int, int>>& os) {
    if (grid().ns > CELLS) {
      const Grid& G = grid(); double x0 = INF, x1 = -INF, y0 = INF, y1 = -INF; Mask m = 0;
      for (auto [ox, oy] : os) for (int n : {a, b}) { P p = G.node[n] + P{ox * HALF, oy * HALF}; x0 = std::min(x0, p.x); x1 = std::max(x1, p.x); y0 = std::min(y0, p.y); y1 = std::max(y1, p.y); }
      double pad = 3 * HALF + 0.01;
      for (int s = 0; s < G.ns; s++) if (G.site[s].x >= x0 - pad && G.site[s].x <= x1 + pad && G.site[s].y >= y0 - pad && G.site[s].y <= y1 + pad) m |= bit(s);
      return m;
    }
    int x0 = INT_MAX, x1 = INT_MIN, y0 = INT_MAX, y1 = INT_MIN; Mask m = 0;
    for (auto [ox, oy] : os) for (int n : {a, b}) { int x = n / NY + ox, y = n % NY + oy; x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y); }
    for (int s = 0; s < CELLS; s++) { int x = grid().siteNode[s] / NY, y = grid().siteNode[s] % NY; if (x >= x0 - 3 && x <= x1 + 3 && y >= y0 - 3 && y <= y1 + 3) m |= bit(s); }
    return m;
  }
  double landedAt(int s) const { return occ[s].empty() ? 0 : occ[s].back().from + S.lift; }
  // 이 칸에 내려놓기 시작할 수 있는 가장 이른 시각
  double freeAt(int s, Mask gone, int h) const {
    double t = 0;
    if (!(gone & bit(s)) && !occ[s].empty()) t = std::max(t, occ[s].back().to);
    t = std::max(t, looseGone(s, gone));
    for (int j = 0; j < S.heads; j++) if (j != h) for (const Window& w : H[j].windows) if (w.swept & bit(s)) t = std::max(t, w.to);
    return t;
  }

  // 칸 s에 걸쳐 있던 벗어난 기물이 모두 떠나는 시각. 도착 직전이 아니라 출발할 때 이미 없어야 한다.
  double looseGone(int s, Mask gone) const {
    double t = 0; Mask m = grid().near[s] & ~bit(s) & ~gone;
    for (int q = CELLS; m && q < grid().ns; q++) if ((m & bit(q)) && !occ[q].empty()) t = std::max(t, occ[q].back().to);
    return t;
  }

  // 나르는 자석들(held)이 붙은 채 격자점 a에서 b로 가는 가장 빠른 경로. 지나는 칸은 out.swept에 적는다.
  bool carryRoute(int h, int a, int b, const std::vector<int>& held, Mask blocked, std::pair<int, int> lo, std::pair<int, int> hi, Traj& out) {
    std::vector<std::pair<int, int>> os; unsigned loads = 0;
    for (int k : held) { os.push_back(offs[k]); loads |= 1u << k; }
    // 두 끝을 감싸는 상자 안의 기물 배치가 같으면 앞서 구한 경로를 다시 쓴다.
    RouteKey key{a * MN + b, (int)(loads * 8 + h), blocked & boxMask(a, b, os)};
    if (auto it = cache.find(key); it != cache.end() && !(it->second.swept & blocked)) { out = it->second; return true; }
    const Grid& G = grid();
    // 벗어난 기물이 있으면 배치가 조금씩 다른 경우가 많아 위의 열쇠가 잘 맞지 않는다. 같은 두 끝 사이에서
    // 찾아 둔 길 가운데 지금 비어 있고 직선에 가까운 것이 있으면 쓰고, 길이 없다고 확인한 배치도 기억한다.
    const bool loose = G.ns > CELLS; RouteKey exact{key.ends, key.kind, blocked}, ends{key.ends, key.kind, 0};
    if (loose) {
      if (auto it = known.find(ends); it != known.end()) {
        const Traj* best = nullptr;
        for (const Traj& t : it->second) if (!(t.swept & blocked) && (!best || t.dur < best->dur)) best = &t;
        if (best && best->dur < Router::GOOD * restTime(dist(G.node[a], G.node[b]), S.carry)) { out = *best; cache[key] = out; return true; }
      }
      if (noRoute.count(exact)) return false;
    }
    std::vector<int> nodes;
    if (!R.route(a, b, held, blocked, lo, hi, nodes)) { if (loose) noRoute.insert(exact); return false; }
    std::vector<P> pts; for (int x : nodes) pts.push_back(G.node[x]);
    std::vector<P> obs;
    if (nodes.size() > 2) for (int q = 0; q < G.ns; q++) if (blocked & bit(q)) for (auto [ox, oy] : os) obs.push_back(G.site[q] - P{ox * HALF, oy * HALF});
    out = B.build(pts, S.carry, obs, true);
    Mask sw = 0;
    for (size_t x = 0; x + 1 < nodes.size(); x++) for (int k : held) sw |= G.sweep(nodes[x], nodes[x + 1], k);
    if (nodes.size() > 2) for (const Seg& g : out.segs) if (g.k == 'A') for (int q = 0; q < G.ns; q++) for (auto [ox, oy] : os)
      if (arcDist(G.site[q] - P{ox * HALF, oy * HALF}, {g.p[0], g.p[1]}, g.p[2], g.p[3], g.p[4] * g.dt) < CLEAR) sw |= bit(q);
    out.swept = sw;
    cache[key] = out;
    if (loose) known[ends].push_back(out);
    return true;
  }

  // 사건 하나(집기 또는 놓기)를 칸의 시간표에 반영한다.
  void settle(int h, const Ev& ev, double t, bool emit) {
    if (std::find(recent.begin(), recent.end(), ev.site) == recent.end()) recent.push_back(ev.site);
    if (ev.pick) {
      occ[ev.site].back().to = t + S.lift; fin &= ~bit(ev.site);
      if (emit) carries.push_back({h, ev.slot, pos->type[ev.piece], ev.site, -1, t, t + S.lift, 0, 0});
      return;
    }
    occ[ev.site].push_back({t, INF}); fin |= bit(ev.site); H[h].last = ev.piece; loc[ev.piece] = ev.site;
    if (emit) for (auto c = carries.rbegin(); c != carries.rend(); ++c) if (c->actuator == h && c->slot == ev.slot) { c->dst = ev.site; c->lower0 = t; c->lower1 = t + S.lift; break; }
  }
  void finishJob(int h, const Job& job) {
    H[h].idle = job.end;
    handoffs += job.kind == 1; evacs += job.kind == 2; batches += job.ev.size() > 2;
    double oldest = INF; for (int j = 0; j < S.heads; j++) oldest = std::min(oldest, H[j].idle);
    std::erase_if(recent, [&](int s) {
      std::erase_if(occ[s], [&](const Occ& o) { return o.to < oldest; });
      return occ[s].empty() || (occ[s].size() == 1 && occ[s][0].from < oldest && occ[s][0].to >= INF);
    });
  }
};
