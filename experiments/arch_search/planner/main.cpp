// 후보 플래너 실행 파일. 국면을 표준 입력으로 받아 국면마다 로그 한 줄을 표준 출력으로 쓴다.
//   planner key=E1 kind=bridge heads=4 axis=0 gap=55 iters=2000 < positions.txt > E1.jsonl
#include <chrono>
#include <memory>
#include "bridge.hpp"
#include "swarm.hpp"
#include "coil_loose.hpp"

static std::vector<P> parsePoints(const std::string& s) {
  std::vector<P> out; std::istringstream in(s); std::string item;
  while (std::getline(in, item, ';')) { size_t c = item.find(','); out.push_back({std::stod(item.substr(0, c)), std::stod(item.substr(c + 1))}); }
  return out;
}

int main(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; size_t e = a.find('='); c.kv[a.substr(0, e)] = a.substr(e + 1); }
  auto positions = readPositions(std::cin);
  std::string kind = c.str("kind", "bridge"), key = c.str("key", "A");
  bool quiet = c.num("quiet", 0) > 0;
  auto began = std::chrono::steady_clock::now();
  auto report = [&](const Position& p, double seconds, const std::string& line, const std::string& extra) {
    auto now = std::chrono::steady_clock::now(); double ms = std::chrono::duration<double, std::milli>(now - began).count(); began = now;
    std::fprintf(stderr, "%d %.4f %.0f %s\n", p.seed, seconds, ms, extra.c_str());
    if (!quiet) std::cout << line << "\n";
  };
  try {
    if (kind == "coil") {
      CoilSpec cs; cs.capacity = (int)c.num("coils", cs.capacity); cs.move = c.num("step_move", cs.move); cs.settle = c.num("step_settle", cs.settle); cs.uses = (int)c.num("coil_uses", cs.uses);
      CoilOptions co; co.iters = (int)c.num("iters", 0); co.startTemp = c.num("t0", co.startTemp); co.endTemp = c.num("t1", co.endTemp);
      auto planner = std::make_unique<CoilPlanner>(cs, co);
      auto loose = std::make_unique<LooseCoilPlanner>(cs, co);
      for (const Position& p : positions) {
        double seconds = 0; bool off = !p.loose.empty();
        std::string line = off ? loose->solve(key, p, &seconds) : planner->solve(key, p, &seconds);
        report(p, seconds, line, off ? loose->stats() : planner->stats());
      }
      return 0;
    }
    FleetSpec s; s.heads = (int)c.num("heads", 2); s.axis = (int)c.num("axis", 1); s.gap = c.num("gap", 80); s.lift = c.num("lift", 0.10);
    s.carry = {c.num("v_carry", 440), c.num("a_carry", 2400)}; s.freeMove = {c.num("v_free", 600), c.num("a_free", 2500)};
    s.slots.clear(); for (P p : parsePoints(c.str("slots", "0,0"))) s.slots.push_back({(int)p.x, (int)p.y});
    s.home = parsePoints(c.str("home", "0,0;0,385"));
    FleetOptions o; o.iters = (int)c.num("iters", 0); o.blend = c.num("blend", 1) > 0; o.cornerCost = c.num("corner", o.cornerCost);
    o.liftCost = c.num("lift_cost", o.liftCost); o.handoffCost = c.num("handoff_cost", o.handoffCost); o.pushCost = c.num("push_cost", o.pushCost);
    o.startTemp = c.num("t0", o.startTemp); o.endTemp = c.num("t1", o.endTemp); o.evalTop = (int)c.num("top", o.evalTop); o.swaps = c.num("swaps", 1) > 0;
    o.look = c.num("look", o.look); o.linkBonus = c.num("link", o.linkBonus); o.batch = (int)c.num("batch", 1); o.batchNear = (int)c.num("batch_near", o.batchNear);
    s.bodyGap = c.num("body_gap", s.bodyGap); s.turnSpeed = c.num("turn_speed", s.turnSpeed); s.turnAccel = c.num("turn_accel", s.turnAccel); s.turnSettle = c.num("turn_settle", s.turnSettle);
    std::unique_ptr<Fleet> planner;
    if (kind == "bridge") planner = std::make_unique<BridgePlanner>(s, o);
    else if (kind == "robot") planner = std::make_unique<SwarmPlanner>(s, o);
    else throw std::runtime_error("모르는 kind: " + kind);
    for (const Position& p : positions) {
      double seconds = 0; std::string line = planner->solve(key, p, &seconds);
      report(p, seconds, line, planner->stats());
    }
  } catch (const std::exception& e) { std::fprintf(stderr, "오류: %s\n", e.what()); return 1; }
  return 0;
}
