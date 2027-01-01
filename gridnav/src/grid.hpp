// A grid of cells, row by row. Nonzero means blocked.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace nav {

struct Grid {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> blocked;

  bool inside(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height; }
  int index(int x, int y) const { return y * width + x; }
  bool free(int x, int y) const { return inside(x, y) && !blocked[static_cast<std::size_t>(index(x, y))]; }
};

// Blocks every cell whose centre lies within `radius` cells of the centre of a blocked cell.
inline Grid inflate(const Grid& in, double radius) {
  Grid out = in;
  const int r = static_cast<int>(std::floor(radius));
  std::vector<std::pair<int, int>> disc;
  for (int dy = -r; dy <= r; ++dy)
    for (int dx = -r; dx <= r; ++dx)
      if (dx * dx + dy * dy <= radius * radius) disc.emplace_back(dx, dy);
  for (int y = 0; y < in.height; ++y)
    for (int x = 0; x < in.width; ++x) {
      if (in.free(x, y)) continue;
      for (const auto& [dx, dy] : disc)
        if (in.inside(x + dx, y + dy)) out.blocked[static_cast<std::size_t>(in.index(x + dx, y + dy))] = 1;
    }
  return out;
}

}  // namespace nav
