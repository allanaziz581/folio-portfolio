// A* on an 8-connected grid. A diagonal step needs both cells beside it to be free.
#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <queue>
#include <tuple>
#include <vector>

#include "grid.hpp"

namespace nav {

constexpr double kDiagonal = 1.4142135623730951;

// The heuristic at a cell is the octile distance times scale + guide_weight * (1 - heat).
// scale 0 is Dijkstra, 1 is A*, more is weighted A*. Cells may be reopened, so the path
// costs at most max(1, scale + guide_weight) times the best one, whatever the heat says.
struct Query {
  Grid grid;
  int start_x = 0, start_y = 0, goal_x = 0, goal_y = 0;
  double inflation = 0, scale = 1, guide_weight = 0;
  std::vector<float> heat;  // empty, or one value from 0 to 1 for each cell
};

struct Answer {
  bool found = false;
  std::int64_t expanded = 0;
  std::int32_t straight = 0, diagonal = 0;  // the cost as whole steps, so that equal costs compare equal
  std::vector<std::int32_t> path;           // cell indices from start to goal
};

inline Answer plan(const Query& q, const Grid& grid) {
  struct Cell { std::int32_t straight = -1, diagonal = 0, parent = -1; };
  const auto cost = [](double s, double d) { return s + d * kDiagonal; };
  Answer a;
  if (!grid.free(q.start_x, q.start_y) || !grid.free(q.goal_x, q.goal_y)) return a;

  std::vector<Cell> cells(grid.blocked.size());
  using Entry = std::tuple<double, double, std::int32_t, std::int32_t, std::int32_t>;  // f, -g, cell, straight, diagonal
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
  const int goal = grid.index(q.goal_x, q.goal_y);
  const auto push = [&](int x, int y, std::int32_t s, std::int32_t d, std::int32_t parent) {
    const int i = grid.index(x, y);
    Cell& c = cells[static_cast<std::size_t>(i)];
    if (c.straight >= 0 && cost(c.straight, c.diagonal) <= cost(s, d)) return;
    c = {s, d, parent};
    const int ax = std::abs(x - q.goal_x), ay = std::abs(y - q.goal_y);
    const double k = q.scale + (q.heat.empty() ? 0.0 : q.guide_weight * (1.0 - static_cast<double>(q.heat[static_cast<std::size_t>(i)])));
    open.emplace(cost(s + k * std::abs(ax - ay), d + k * std::min(ax, ay)), -cost(s, d), i, s, d);
  };
  push(q.start_x, q.start_y, 0, 0, -1);

  constexpr std::array<std::pair<int, int>, 8> steps{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};
  while (!open.empty()) {
    const auto [f, g, i, s, d] = open.top();
    open.pop();
    const Cell& c = cells[static_cast<std::size_t>(i)];
    if (c.straight != s || c.diagonal != d) continue;  // a shorter way was found after this was queued
    if (i == goal) {
      a.found = true;
      a.straight = s;
      a.diagonal = d;
      for (std::int32_t at = goal; at >= 0; at = cells[static_cast<std::size_t>(at)].parent) a.path.push_back(at);
      std::reverse(a.path.begin(), a.path.end());
      return a;
    }
    ++a.expanded;
    const int x = i % grid.width, y = i / grid.width;
    for (const auto& [dx, dy] : steps) {
      if (!grid.free(x + dx, y + dy)) continue;
      const bool slanted = dx != 0 && dy != 0;
      if (slanted && (!grid.free(x + dx, y) || !grid.free(x, y + dy))) continue;
      push(x + dx, y + dy, s + !slanted, d + slanted, i);
    }
  }
  return a;
}

}  // namespace nav
