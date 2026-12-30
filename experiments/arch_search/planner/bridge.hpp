// 레일을 함께 쓰는 브릿지 N개(후보 A, B, E1, E2).
//
// 정해진 다른 브릿지의 동작과 간격이 모자라면 출발을 늦추고, 멈춰 선 브릿지가 길을 막으면 밀어낸다.
#pragma once
#include "fleet.hpp"

class BridgePlanner : public Fleet {
 public:
  static constexpr double PAD = 0.07;  // 표본(DT) 사이에서 간격이 줄어들 수 있는 최대치

  BridgePlanner(const FleetSpec& s, const FleetOptions& o) : Fleet(s, o) {
    double lo = 0, hi = 0, clo = 0, chi = 0;
    for (auto [x, y] : S.slots) {
      double a = (S.axis ? y : x) * CELL, c = (S.axis ? x : y) * CELL;
      lo = std::min(lo, a); hi = std::max(hi, a); clo = std::min(clo, c); chi = std::max(chi, c);
    }
    need = S.gap + hi - lo;
    double rmin = S.axis ? YMIN : XMIN, rmax = S.axis ? YMAX : XMAX, cmin = S.axis ? XMIN : YMIN, cmax = S.axis ? XMAX : YMAX;
    for (int h = 0; h < S.heads; h++) {
      rlo[h] = rmin - lo + need * h; rhi[h] = rmax - hi - need * (S.heads - 1 - h);
      double cl = cmin - clo, ch = cmax - chi;
      plo = cl; phi = ch;
      P a = S.axis ? P{cl, rlo[h]} : P{rlo[h], cl}, b = S.axis ? P{ch, rhi[h]} : P{rhi[h], ch};
      nlo[h] = {(int)std::ceil(a.x / HALF + 6 - 1e-9), (int)std::ceil(a.y / HALF - 1e-9)};
      nhi[h] = {(int)std::floor(b.x / HALF + 6 + 1e-9), (int)std::floor(b.y / HALF + 1e-9)};
    }
    computeReach();
  }

 private:
  struct Rail { int len = 0; std::vector<float> u; };  // 레일 방향 좌표를 DT 간격으로 적은 것. 끝난 뒤에는 멈춰 있다
  Rail rail[MAXH];
  double need = 0, rlo[MAXH], rhi[MAXH];   // 이웃 기준점의 최소 간격과 브릿지마다 갈 수 있는 범위
  double plo = 0, phi = 0;                 // 브릿지를 따라 기준점이 갈 수 있는 범위
  std::pair<int, int> nlo[MAXH], nhi[MAXH];

  double axisOf(P p) const { return S.axis ? p.y : p.x; }
  int refNode(int h, int s, int slot) const override {
    if (s >= CELLS) {
      int m = grid().slotNode(s, slot); P p = grid().node[m]; double u = axisOf(p), v = S.axis ? p.x : p.y;
      return u < rlo[h] || u > rhi[h] || v < plo || v > phi ? -1 : m;
    }
    int n = grid().siteNode[s], x = n / NY - offs[slot].first, y = n % NY - offs[slot].second;
    return x < nlo[h].first || x > nhi[h].first || y < nlo[h].second || y > nhi[h].second ? -1 : x * NY + y;
  }
  void resetUnits() override { for (int h = 0; h < S.heads; h++) { rail[h].len = 0; if (rail[h].u.empty()) rail[h].u.resize(MAXK); } }

  // 사건 순서대로 이동하는 데 드는 시간을 계산하고, 다른 브릿지와 부딪히지 않게 늦추거나 밀어낸다.
  bool evaluate(int h, Job& job, double nominal, double bound) override {
    const Unit& me = H[h];
    double limit = me.idle; for (int j = 0; j < S.heads; j++) limit = std::max(limit, H[j].idle);
    double delay = 0;
    for (int round = 0; round < 12; round++) {
      if (!layout(h, job, me.idle + delay)) return false;
      double spare = std::min(limit - me.idle + 4, bound - (job.end - me.idle - nominal));
      if (spare < 0) return false;  // 이미 찾은 후보보다 나을 수 없다
      int shift = fit(h, job, (int)(spare / DT));
      if (shift < 0) return false;
      if (shift == 0) {
        job.waste = job.end - me.idle - nominal + O.pushCost * job.push;
        return true;
      }
      delay += shift * DT;
    }
    return false;
  }

  bool layout(int h, Job& job, double t) {
    const Grid& G = grid();
    P cur = H[h].pos; int at = -1; Mask gone = 0, added = 0;
    std::vector<int> held;  // 들고 있는 자석
    size_t m = job.ev.size();
    if (job.legs.size() != m) { job.legs.assign(m, {}); job.evAt.assign(m, 0); }
    for (size_t e = 0; e < m; e++) {
      const Ev& ev = job.ev[e]; int r = refNode(h, ev.site, ev.slot); P to = G.node[r]; Leg& leg = job.legs[e];
      if (e > 0 && r == at) {
        // 앞 사건과 같은 자리: 동시에 올리고 내린다. 다만 다른 브릿지가 그 칸에 내려놓거나 그 칸에서
        // 집어 가는 중이면 끝날 때까지 기다린다.
        leg = {}; leg.start = job.evAt[e - 1];
        job.evAt[e] = std::max(job.evAt[e - 1], ev.pick ? landedAt(ev.site) : freeAt(ev.site, gone, h));
      } else {
        if (e > 0) t = job.evAt[e - 1] + S.lift;
        double wait = 0;
        if (!ev.pick) wait = std::max(wait, freeAt(ev.site, gone, h));
        if (held.empty()) {
          if (leg.t.segs.empty()) leg.t = B.build({cur, to}, S.freeMove, {}, true);
          leg.loaded = false; leg.start = t;
          t += leg.t.dur;
        } else {
          // 도착 칸이 비는 때에 맞춰, 들어 올린 자리에서 기다렸다가 출발한다.
          leg.loaded = true;
          // 하나만 들고 있으면 도착 칸이 비는 시각은 wait로 지킨다. 여럿이면 다른 기물이 그 칸 위를
          // 지날 수 있으므로 이동하는 내내 비어 있어야 한다. 집을 기물 위로도 지나면 안 된다.
          Mask here = !ev.pick && held.size() == 1 ? bit(ev.site) : 0;
          bool ok = false;
          for (int tries = 0; tries < 3 && !ok; tries++) {
            if (!ev.pick) t = std::max(t, looseGone(ev.site, gone));
            if (!leg.t.segs.empty()) {
              double s = std::max(t, wait - leg.t.dur);
              Mask b = ((blockedDuring(s, s + leg.t.dur + S.lift) & ~gone) | added) & ~here;
              if (!(b & leg.t.swept)) { leg.start = s; t = s + leg.t.dur; ok = true; break; }
            }
            double s = std::max(t, wait - 1.2 * restTime(dist(cur, to), S.carry));
            double guess = tries == 0 ? restTime(dist(cur, to), S.carry) * 1.25 + 0.25 : 3.0;
            Mask b = ((blockedDuring(s, s + guess) & ~gone) | added) & ~here;
            if (!carryRoute(h, at, r, held, b, nlo[h], nhi[h], leg.t)) return false;
          }
          if (!ok) return false;
        }
        if (ev.pick) t = std::max(t, landedAt(ev.site));
        job.evAt[e] = t;
        cur = to; at = r;
      }
      if (ev.pick) { held.push_back(ev.slot); gone |= bit(ev.site); added &= ~bit(ev.site); }
      else { held.erase(std::find(held.begin(), held.end(), ev.slot)); added |= bit(ev.site); }
    }
    job.end = job.evAt[m - 1] + S.lift;
    return true;
  }
  // job을 몇 표본(DT)만큼 더 늦추면 모든 브릿지와 간격을 지키는지 구한다. 안 되면 -1.
  // 0이면 지금 시간표 그대로 실행할 수 있고, job.yields에 밀어낼 브릿지가 들어 있다.
  int fit(int h, Job& job, int maxShift) {
    thread_local std::vector<float> mine;
    int k0 = (int)std::floor(H[h].idle / DT), k1 = (int)std::ceil(job.end / DT) + 1;
    if (k1 + maxShift >= MAXK - 400) return -1;
    mine.resize(k1 - k0 + 1);
    size_t e = 0, g = 0; double here = axisOf(H[h].pos);
    for (int k = k0; k <= k1; k++) {
      double t = k * DT;
      while (e < job.legs.size() && t >= job.legs[e].start + job.legs[e].t.dur) {
        if (!job.legs[e].t.segs.empty()) here = axisOf(at(job.legs[e].t.segs.back(), 1e9));
        e++; g = 0;
      }
      double v = here;
      if (e < job.legs.size() && t >= job.legs[e].start && !job.legs[e].t.segs.empty()) {
        const auto& segs = job.legs[e].t.segs; double s = t - job.legs[e].start;
        while (g + 1 < segs.size() && s >= segs[g + 1].t0) g++;
        v = axisOf(at(segs[g], s - segs[g].t0));
      }
      mine[k - k0] = (float)v;
    }
    for (int shift = 0; shift <= maxShift;) {
      int more = clear(h, job, mine, k0, shift);
      if (more <= 0) return more ? -1 : shift;
      shift += more;
    }
    return -1;
  }

  // inner를 shift만큼 늦췄을 때 outer와 간격을 지키면 0, 아니면 더 늦춰야 하는 표본 수.
  // 어긋난 순간마다 그 순간을 피할 수 있는 가장 작은 지연으로 건너뛴다. 풀 수 없으면 -1.
  int conflict(int dir, const std::vector<float>& inner, int shift, const std::vector<float>& outer) const {
    int n = (int)inner.size(), m = (int)outer.size(), began = shift;
    double want = need + PAD;
    for (int pass = 0; pass < 50; pass++) {
      int entry = shift;
      for (int i = 0; i < std::max(n + shift, m); i++) {
        double line = dir * (double)outer[std::min(i, m - 1)] - need;
        int here = std::min(i - shift, n - 1);
        if (here < 0) {
          if (dir * (double)inner[0] > line + 1e-3) return -1;
          continue;
        }
        double c = dir * (double)inner[here];
        if (c <= line + 1e-3) {
          // 표본 사이에서 방향이 바뀌어 스치는 순간에는 PAD만큼 더 떨어져 있어야 한다.
          if (c <= line - PAD + 1e-2) continue;
          // 간격을 꽉 채운 채 상대를 뒤쫓기 시작하거나 뒤쫓다 멈추면 표본 사이에서 살짝 모자랄 수 있다. 한 표본 늦춘다.
          bool follow = here + 1 < n && dir * ((double)inner[here + 1] - inner[here]) > 1e-4;
          bool caught = here > 0 && i > 0 && i < m && dir * ((double)inner[here] - inner[here - 1]) > 1e-4 && std::fabs((double)outer[i] - outer[i - 1]) > 1e-4;
          if (line - c < 0.02 && i < m - 1 && (follow || caught)) { shift++; continue; }
          auto spare = [&](int a, int b) { return dir * (double)outer[std::clamp(a, 0, m - 1)] - need - dir * (double)inner[std::clamp(b, 0, n - 1)]; };
          double now = line - c, before = spare(i - 1, here - 1), after = spare(i + 1, here + 1);
          // 두 표본의 간격이 같으면 가장 가까운 순간이 그 사이에 있을 수 있으므로 하나 더 떨어진 표본과 비교한다.
          if (std::fabs(before - now) <= 1e-4) before = spare(i - 2, here - 2);
          if (std::fabs(after - now) <= 1e-4) after = spare(i + 2, here + 2);
          if (before <= now + 1e-4 || after <= now + 1e-4) continue;
          line -= want - need - 1e-2;
        }
        // 상대가 멈춘 뒤에도 막힌다면, 늦춘 만큼 밀어낼 거리를 다시 계산해야 한다.
        if (i >= m - 1) return shift > began ? shift - began : -1;
        int q = here;
        while (q >= 0 && dir * (double)inner[q] > line) q--;
        if (q < 0) return -1;
        shift += std::max(1, i - shift - q);
      }
      if (shift == entry) return shift - began;
    }
    return -1;
  }

  // 0: 가능, 양수: 이만큼 더 늦춰서 다시 볼 것, -1: 불가능
  int clear(int h, Job& job, const std::vector<float>& mine, int k0, int shift) {
    thread_local std::vector<float> tracks[MAXH];
    job.yields.clear(); job.push = 0;
    double want = need + PAD;
    for (int dir = -1; dir <= 1; dir += 2) {
      double goals[MAXH]; int last = h;  // last까지 밀어내야 한다
      double extreme = 0;
      for (int j = h + dir; j >= 0 && j < S.heads; j += dir) {
        const Rail& o = rail[j]; double park = axisOf(H[j].pos);
        if (j == h + dir) {  // 상대가 할 일을 마친 뒤에 내가 가장 깊이 들어가는 곳
          extreme = dir * (double)mine.back();
          for (int i = std::max(0, o.len - k0 - shift); i < (int)mine.size(); i++) extreme = std::max(extreme, dir * (double)mine[i]);
          if (o.len - k0 < shift) extreme = std::max(extreme, dir * (double)mine[0]);
        }
        if (dir * park - extreme >= need - 1e-3) break;
        double goal = std::min(extreme + want, dir > 0 ? rhi[j] : -rlo[j]);
        if (goal - extreme < need - 1e-3) return -1;
        goals[j] = dir * goal; last = j; extreme = goal;
      }
      // 바깥쪽 브릿지부터 비켜난다. 안쪽은 바깥쪽 길이 열리는 때에 맞춰 출발한다.
      for (int j = last; j != h; j -= dir) {
        const Rail& o = rail[j]; double park = axisOf(H[j].pos), L = std::fabs(goals[j] - park), T = restTime(L, S.freeMove), sign = goals[j] > park ? 1 : -1;
        std::vector<float>& track = tracks[j]; int startK = std::max((int)std::ceil(H[j].idle / DT), k0), size = startK - k0 + (int)std::ceil(T / DT) + 2;
        int wait = 0;
        if (k0 + size + 1200 >= MAXK) return -1;
        // 기다렸다가 출발하는 비켜나기를 wait만큼 늦춘 궤적으로 만든다.
        auto fill = [&] {
          track.resize(size + wait);
          for (int i = 0; i < size + wait; i++) {
            int k = k0 + i;
            track[i] = k < o.len && k < startK ? o.u[k] : (float)(park + sign * travelled(L, (k - startK - wait) * DT, S.freeMove));
          }
        };
        fill();
        int next = j + dir;
        if (next >= 0 && next < S.heads) {
          if (j == last) copyTrack(next, k0, tracks[next]);
          for (int guard = 0; guard < 400; guard++) {
            int more = conflict(dir, track, 0, tracks[next]);
            if (more < 0 || wait > 1000) return -1;
            if (!more) break;
            wait += more; fill();
          }
        }
        job.yields.push_back({(double)j, (startK + wait) * DT, park, goals[j]}); job.push += T;
      }
      int first = h + dir;
      if (first < 0 || first >= S.heads) continue;
      if (last == h) copyTrack(first, k0, tracks[first]);
      if (int more = conflict(dir, mine, shift, tracks[first])) return more;
    }
    return 0;
  }
  void copyTrack(int j, int k0, std::vector<float>& out) const {
    const Rail& o = rail[j]; out.clear();
    for (int k = k0; k < o.len; k++) out.push_back(o.u[k]);
    out.push_back((float)axisOf(H[j].pos));
  }
  static double travelled(double L, double t, Limits l) {
    double T = restTime(L, l); if (t <= 0) return 0; if (t >= T) return L;
    double pk = std::min(l.v, std::sqrt(L * l.a)), r = pk / l.a;
    if (t < r) return l.a * t * t / 2;
    if (t <= T - r) return pk * (t - r / 2);
    return L - l.a * (T - t) * (T - t) / 2;
  }

  void append(int h, const Traj& t, double start, bool emit) {
    Unit& me = H[h]; Rail& r = rail[h];
    int k1 = (int)std::ceil((start + t.dur) / DT);
    double park = axisOf(me.pos);
    for (; r.len < (int)std::ceil(start / DT); r.len++) r.u[r.len] = (float)park;
    size_t g = 0;
    for (; r.len <= k1; r.len++) {
      double s = r.len * DT - start; while (g + 1 < t.segs.size() && s >= t.segs[g + 1].t0) g++;
      r.u[r.len] = (float)axisOf(at(t.segs[g], s - t.segs[g].t0));
    }
    me.pos = at(t.segs.back(), 1e9);
    if (emit) for (Seg s : t.segs) { s.t0 += start; me.segs.push_back(s); }
  }

  void commit(int h, Job& job, bool emit) override {
    for (auto [j, start, from, to] : job.yields) {
      Unit& o = H[(int)j]; P goal = o.pos; (S.axis ? goal.y : goal.x) = to;
      Traj t = B.build({o.pos, goal}, S.freeMove, {}, true);
      append((int)j, t, start, emit); o.pos = goal; o.idle = std::max(o.idle, start + t.dur); pushes++;
    }
    Unit& me = H[h]; me.windows.clear();
    for (size_t e = 0; e < job.ev.size(); e++) {
      Leg& leg = job.legs[e]; const Ev& ev = job.ev[e];
      if (!leg.t.segs.empty()) {
        append(h, leg.t, leg.start, emit);
        me.pos = grid().node[refNode(h, ev.site, ev.slot)];
        if (leg.loaded) me.windows.push_back({leg.t.swept, leg.start, leg.start + leg.t.dur});
      }
      settle(h, ev, job.evAt[e], emit);
    }
    finishJob(h, job);
  }
};
