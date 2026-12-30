// 판 밑을 돌아다니는 차동구동 미니 로봇 군집(후보 D).
//
// 로봇마다 Space-Time A*로 경로를 찾는다. 이미 정해진 다른 로봇의 궤적은 시간에 따라 움직이는
// 장애물이고, 격자점에서 기다렸다가 출발할 수 있다. 꺾을 때마다 멈춰서 제자리 선회하고 정착한다.
// 멈춰 있는 로봇이 길을 막으면 비켜 세운 뒤 다시 찾는다(우선순위 기반 다중 경로 계획).
#pragma once
#include "fleet.hpp"

class SwarmPlanner : public Fleet {
 public:
  static constexpr double PAD = 0.5;  // 표본 사이에서 두 로봇이 가까워질 수 있는 최대치

  SwarmPlanner(const FleetSpec& s, const FleetOptions& o) : Fleet(s, o) { computeReach(); }

 private:
  struct Track { std::vector<float> x, y; P park; double heading = 0; };  // DT 간격의 위치. 끝난 뒤에는 park
  struct Step { double turnStart, turnDur, from, to, runStart; P a, b; };  // 선회 한 번과 직선 주행 한 번
  struct Way { std::vector<Step> steps; double arrive = 0, heading = 0; Mask swept = 0; double start = 0; };
  Track track[MAXH];

  int refNode(int, int s, int) const override { return grid().siteNode[s]; }
  std::string extra(int) const override { return ",\"heading\":0"; }
  void resetUnits() override { for (int h = 0; h < S.heads; h++) { track[h].x.clear(); track[h].y.clear(); track[h].park = S.home[h]; track[h].heading = 0; } }

  double turnTime(double a) const {
    a = std::fabs(a);
    if (a < 1e-9) return 0;
    double spin = a <= S.turnSpeed * S.turnSpeed / S.turnAccel ? 2 * std::sqrt(a / S.turnAccel) : a / S.turnSpeed + S.turnSpeed / S.turnAccel;
    return spin + S.turnSettle;
  }
  static P where(const Track& t, int k) { return k < (int)t.x.size() ? P{t.x[k], t.y[k]} : t.park; }

  // 로봇 h가 a에서 b로 [t, t + 주행 시간] 동안 달리고 hold초 더 머무를 때 처음 부딪히는 시각. 없으면 INF
  double hit(int h, P a, P b, double t, double hold, Limits l) const {
    double L = dist(a, b), T = L > 0 ? restTime(L, l) : 0, limit = S.bodyGap + PAD, reach = 2 * S.freeMove.v * DT;
    P u = L > 0 ? (b - a) * (1 / L) : P{}; double first = INF;
    for (int j = 0; j < S.heads; j++) if (j != h) {
      const Track& o = track[j];
      int last = (int)std::ceil((t + T + std::min(hold, 1e6)) / DT) + 1, end = std::max((int)o.x.size(), (int)std::ceil((t + T) / DT) + 1);
      for (int k = std::max(0, (int)std::floor(t / DT)); k <= std::min(last, end); ) {
        P me = a + u * travel(L, k * DT - t, l);
        double d = dist(me, where(o, k));
        if (d < limit) { first = std::min(first, k * DT); break; }
        k += std::max(1, (int)((d - limit) / reach));
      }
    }
    return first;
  }
  static double travel(double L, double t, Limits l) {
    if (t <= 0 || L <= 0) return 0;
    double T = restTime(L, l); if (t >= T) return L;
    double pk = std::min(l.v, std::sqrt(L * l.a)), r = pk / l.a;
    if (t < r) return l.a * t * t / 2;
    if (t <= T - r) return pk * (t - r / 2);
    return L - l.a * (T - t) * (T - t) / 2;
  }

  // Space-Time A*. t0부터 a에 서 있고 leave 이후에 출발할 수 있다. 도착한 뒤 hold초 동안 안전해야 한다.
  bool spaceTime(int h, P a, double heading, int goal, double t0, double leave, double hold, Limits l, bool loaded, Mask blocked, double giveUp, Way& out, int startNode = -1, bool wide = false) {
    const Grid& G = grid();
    struct Label { P p; int node; double heading, t; int parent; Step step; };
    struct Item { double f, arrive; int parent, node; double wait; bool checked; bool operator<(const Item& o) const { return f > o.f; } };
    thread_local std::vector<Label> labels; labels.clear();
    thread_local std::array<double, MN> settled; settled.fill(INF);
    std::priority_queue<Item> open;
    P target = G.node[goal]; if (startNode < 0) startNode = Grid::nodeAt(a);
    labels.push_back({a, startNode, heading, t0, -1, {}});
    if (dist(a, target) < 1e-6) {
      if (hit(h, a, a, t0, hold, l) < INF) return false;
      out = {}; out.arrive = t0; out.heading = heading; out.start = t0;
      return true;
    }
    auto expand = [&](int id) {
      Label L = labels[id];
      auto push = [&](int m) {
        P q = G.node[m]; double d = dist(L.p, q);
        if (d < 1e-6 || settled[m] <= L.t || (loaded && (G.sweep(L.node, m, 0) & blocked))) return;
        double turn = turnTime(std::remainder(std::atan2(q.y - L.p.y, q.x - L.p.x) - L.heading, PI));
        double ready = id == 0 ? std::max(L.t, leave - turn) : L.t, arrive = ready + turn + restTime(d, l);
        // 목적지가 바로 보이지 않으면 적어도 한 번은 더 멈춰서 돌아야 한다.
        double rest = m == goal ? 0 : restTime(dist(q, target), l) + S.turnSettle + (loaded && (G.sweep(m, goal, 0) & blocked) ? 0.25 : 0.0);
        if (arrive + rest < giveUp) open.push({arrive + rest, arrive, id, m, ready - L.t, false});
      };
      push(goal);
      for (int m : wide ? G.turns : G.corners) push(m);
    };
    expand(0);
    int budget = 3000;
    while (!open.empty() && budget-- > 0) {
      Item it = open.top(); open.pop();
      if (it.arrive >= settled[it.node]) continue;
      Label L = labels[it.parent]; P q = G.node[it.node];
      double d = dist(L.p, q), run = restTime(d, l), h1 = std::atan2(q.y - L.p.y, q.x - L.p.x);
      double delta = std::remainder(h1 - L.heading, PI), turn = turnTime(delta);
      if (!it.checked) {
        // 기다리는 동안과 달리는 동안 모두 안전한 가장 이른 출발 시각을 찾는다.
        double wait = it.wait, stay = hit(h, L.p, L.p, L.t, 1e6, l), stop = it.node == goal ? hold : 0;
        bool ok = false;
        for (; wait < it.wait + 2.5; wait += 0.05) {
          if (L.t + wait + turn > stay - 0.02) break;
          if (hit(h, L.p, q, L.t + wait + turn, stop, l) >= INF) { ok = true; break; }
        }
        if (!ok) continue;
        double late = wait - it.wait;
        it.checked = true; it.wait = wait; it.arrive += late; it.f += late;
        if (late > 0) { if (it.f < giveUp) open.push(it); continue; }
      }
      settled[it.node] = it.arrive;
      Step s{L.t + it.wait, turn, L.heading, L.heading + delta, L.t + it.wait + turn, L.p, q};
      labels.push_back({q, it.node, L.heading + delta, L.t + it.wait + turn + run, it.parent, s});
      if (it.node == goal) {
        out = {}; out.arrive = labels.back().t; out.heading = labels.back().heading;
        for (int i = (int)labels.size() - 1; i > 0; i = labels[i].parent) { out.steps.push_back(labels[i].step); if (loaded) out.swept |= G.sweep(labels[i].node, labels[labels[i].parent].node, 0); }
        std::reverse(out.steps.begin(), out.steps.end());
        out.start = out.steps[0].turnStart;
        return true;
      }
      expand((int)labels.size() - 1);
    }
    return false;
  }

  void extendTrack(Track& t, const Way& w, Limits l) const {
    for (const Step& s : w.steps) {
      double L = dist(s.a, s.b), T = restTime(L, l); P u = (s.b - s.a) * (1 / L);
      int k0 = (int)std::ceil(s.runStart / DT), k1 = (int)std::ceil((s.runStart + T) / DT);
      while ((int)t.x.size() < k0) { t.x.push_back((float)t.park.x); t.y.push_back((float)t.park.y); }
      for (int k = (int)t.x.size(); k <= k1; k++) { P p = s.a + u * travel(L, k * DT - s.runStart, l); t.x.push_back((float)p.x); t.y.push_back((float)p.y); }
      t.park = s.b;
    }
    t.heading = w.heading;
  }

  // 빈손 이동과 운반을 차례로 계획한다. 실패하면 false
  bool journey(int h, Job& job, double giveUp, Way& go, Way& carry) {
    const Ev &pickEv = job.ev[0], &dropEv = job.ev[1]; const Grid& G = grid();
    P src = G.site[pickEv.site], dst = G.site[dropEv.site];
    double t = H[h].idle, at = 0, hold = S.lift;
    for (int tries = 0; ; tries++) {
      if (tries == 4 || !spaceTime(h, H[h].pos, track[h].heading, G.siteNode[pickEv.site], t, t, hold, S.freeMove, false, 0, giveUp, go)) return false;
      at = std::max(go.arrive, landedAt(pickEv.site));
      // 다른 로봇이 내려놓기를 기다리는 동안에도 부딪히지 않아야 한다.
      if (at + S.lift - go.arrive <= hold + 1e-9) break;
      hold = at + S.lift - go.arrive;
    }
    double up = at + S.lift, direct = restTime(dist(src, dst), S.carry);
    double leave = std::max({up, freeAt(dropEv.site, bit(pickEv.site), h) - direct, looseGone(dropEv.site, bit(pickEv.site))});
    for (double guess : {direct * 1.25 + 1.0, 6.0}) {
      Mask b = blockedDuring(leave, leave + guess) & ~bit(pickEv.site) & ~bit(dropEv.site);
      auto plan = [&](bool wide) { return spaceTime(h, src, go.heading, G.siteNode[dropEv.site], up, leave, 1e6, S.carry, true, b, giveUp, carry, G.siteNode[pickEv.site], wide); };
      // 벗어난 기물 사이를 지나려면 모서리가 아닌 곳에서도 꺾어야 할 수 있다.
      if (!plan(false) && !(G.ns > CELLS && plan(true))) return false;
      if (!(blockedDuring(carry.start, carry.arrive + S.lift) & ~bit(pickEv.site) & ~bit(dropEv.site) & carry.swept)) {
        job.evAt = {at, carry.arrive}; job.end = carry.arrive + S.lift;
        return true;
      }
    }
    return false;
  }

  std::vector<std::pair<int, Way>> yieldWays;  // 마지막 evaluate()에서 비켜 세운 로봇
  struct Kept { Way go, carry; std::vector<std::pair<int, Way>> yields; };
  std::vector<Kept> kept;  // job.yields[0][0]이 가리키는 상세 계획

  bool evaluate(int h, Job& job, double nominal, double bound) override {
    double giveUp = std::min(H[h].idle + nominal + bound, H[h].idle + 14);
    Way go, carry; yieldWays.clear(); job.push = 0;
    bool ok = journey(h, job, giveUp, go, carry);
    if (!ok && bound > 1e9) ok = clearTheWay(h, job, go, carry);  // 다른 후보가 없을 때만 비켜 세운다
    if (!ok) return false;
    job.waste = job.end - H[h].idle - nominal + O.pushCost * job.push;
    kept.push_back({std::move(go), std::move(carry), yieldWays});
    job.yields = {{(double)kept.size() - 1, 0, 0, 0}};
    return true;
  }

  // 멈춰 있는 로봇을 내 경로 밖의 가까운 자리로 보낸 뒤 다시 계획한다.
  bool clearTheWay(int h, Job& job, Way& go, Way& carry) {
    const Grid& G = grid(); P src = G.site[job.ev[0].site], dst = G.site[job.ev[1].site];
    Track saved[MAXH]; for (int j = 0; j < S.heads; j++) saved[j] = track[j];
    Mask b = fin & ~bit(job.ev[0].site) & ~bit(job.ev[1].site);
    std::vector<int> nodes; bool ok = R.route(G.siteNode[job.ev[0].site], G.siteNode[job.ev[1].site], {0}, b, {0, 0}, {NX - 1, NY - 1}, nodes);
    std::vector<P> line{H[h].pos, src}; if (ok) for (int n : nodes) line.push_back(G.node[n]); line.push_back(dst);
    auto far = [&](P p) { double d = INF; for (size_t i = 0; i + 1 < line.size(); i++) d = std::min(d, Grid::segDist(p, line[i], line[i + 1])); return d; };
    for (int j = 0; ok && j < S.heads; j++) if (j != h && far(track[j].park) < S.bodyGap + 1) {
      std::vector<std::pair<double, int>> spots;
      for (int n = 0; n < NN; n++) {
        P p = G.node[n]; if (far(p) < S.bodyGap + 1) continue;
        bool free = true; for (int k = 0; k < S.heads; k++) if (k != j && k != h && dist(p, track[k].park) < S.bodyGap + 1) free = false;
        if (free) spots.push_back({dist(p, track[j].park), n});
      }
      std::sort(spots.begin(), spots.end());
      bool moved = false; double t = std::max(H[j].idle, H[h].idle);
      for (size_t i = 0; i < spots.size() && i < 60 && !moved; i += 1 + i / 4) {
        Way w;
        if (!spaceTime(j, track[j].park, track[j].heading, spots[i].second, t, t, 1e6, S.freeMove, false, 0, t + 6, w)) continue;
        extendTrack(track[j], w, S.freeMove); yieldWays.push_back({j, w}); job.push += w.arrive - t; moved = true;
      }
      ok = moved;
    }
    if (ok) ok = journey(h, job, H[h].idle + 20, go, carry);
    for (int j = 0; j < S.heads; j++) track[j] = saved[j];
    if (!ok) yieldWays.clear();
    return ok;
  }

  void drive(int h, const Way& w, Limits l, bool emit) {
    extendTrack(track[h], w, l);
    if (emit) for (const Step& s : w.steps) {
      if (s.turnDur > 0) H[h].segs.push_back({'T', s.turnStart, s.turnDur, {s.a.x, s.a.y, s.from, s.to}});
      double L = dist(s.a, s.b); std::vector<Seg> line; emitLine(&line, 0, s.a, (s.b - s.a) * (1 / L), L, 0, 0, l);
      for (Seg g : line) { g.t0 += s.runStart; H[h].segs.push_back(g); }
    }
    if (!w.steps.empty()) H[h].pos = w.steps.back().b;
  }

  void commit(int h, Job& job, bool emit) override {
    Kept k = std::move(kept[(int)job.yields[0][0]]); kept.clear();
    for (auto& [j, w] : k.yields) { drive(j, w, S.freeMove, emit); H[j].idle = std::max(H[j].idle, w.arrive); pushes++; }
    drive(h, k.go, S.freeMove, emit); drive(h, k.carry, S.carry, emit);
    H[h].windows = {{k.carry.swept, k.carry.start, k.carry.arrive}};
    settle(h, job.ev[0], job.evAt[0], emit); settle(h, job.ev[1], job.evAt[1], emit);
    finishJob(h, job);
  }
};
