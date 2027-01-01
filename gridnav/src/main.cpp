// gridnav THREADS < queries > answers
// Both streams are binary in the byte order of the machine; gridnav/planner.py is the other end.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#include "astar.hpp"
#include "pool.hpp"

namespace {
constexpr int kMaxSide = 4096;
constexpr int kMaxThreads = 64;
constexpr std::size_t kQueueLength = 64;

template <class T> void read(T* to, std::size_t n) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (n && std::fread(to, sizeof(T), n, stdin) != n) throw std::runtime_error("input ends early");
}
template <class T> void write(const T* from, std::size_t n) {
  if (n && std::fwrite(from, sizeof(T), n, stdout) != n) throw std::runtime_error("cannot write");
}

nav::Query read_query() {
  std::int32_t h[7];  // width, height, start x, start y, goal x, goal y, has heat
  double d[3];        // inflation, scale, guide weight
  read(h, 7);
  read(d, 3);
  if (h[0] < 1 || h[1] < 1 || h[0] > kMaxSide || h[1] > kMaxSide) throw std::runtime_error("bad grid size");
  for (double v : d) if (!(v >= 0 && v <= 1000)) throw std::runtime_error("bad parameter");
  nav::Query q;
  const std::size_t n = static_cast<std::size_t>(h[0]) * static_cast<std::size_t>(h[1]);
  q.grid = {h[0], h[1], std::vector<std::uint8_t>(n)};
  q.start_x = h[2], q.start_y = h[3], q.goal_x = h[4], q.goal_y = h[5];
  q.inflation = d[0], q.scale = d[1], q.guide_weight = d[2];
  read(q.grid.blocked.data(), n);
  if (h[6]) {
    q.heat.resize(n);
    read(q.heat.data(), n);
    for (float v : q.heat) if (!(v >= 0 && v <= 1)) throw std::runtime_error("heat outside 0 to 1");
  }
  return q;
}

std::int64_t since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count();
}

void run(std::size_t threads) {
  std::int32_t count = 0;
  read(&count, 1);
  if (count < 0) throw std::runtime_error("bad count");
  std::vector<nav::Query> queries;
  for (std::int32_t i = 0; i < count; ++i) queries.push_back(read_query());

  // Each job writes only to its own place, so the output does not depend on the order of the work.
  std::vector<nav::Answer> answers(queries.size());
  std::vector<std::int64_t> search_ns(queries.size());
  const auto begin = std::chrono::steady_clock::now();
  nav::Pool pool(threads, kQueueLength);
  for (std::size_t i = 0; i < queries.size(); ++i)
    pool.submit([&, i] {
      const nav::Grid grid = nav::inflate(queries[i].grid, queries[i].inflation);
      const auto t = std::chrono::steady_clock::now();
      answers[i] = nav::plan(queries[i], grid);
      search_ns[i] = since(t);
    });
  pool.finish();
  const std::int64_t wall = since(begin);

  write(&wall, 1);
  for (std::size_t i = 0; i < answers.size(); ++i) {
    const auto& a = answers[i];
    const std::int64_t numbers[6] = {a.found, a.expanded, a.straight, a.diagonal, search_ns[i], static_cast<std::int64_t>(a.path.size())};
    write(numbers, 6);
    write(a.path.data(), a.path.size());
  }
  if (std::fflush(stdout)) throw std::runtime_error("cannot write");
}
}  // namespace

int main(int argc, char** argv) {
  const int threads = argc == 2 ? std::atoi(argv[1]) : 0;
  if (threads < 1 || threads > kMaxThreads) return std::fprintf(stderr, "usage: gridnav THREADS < queries > answers\n"), 2;
  try {
    run(static_cast<std::size_t>(threads));
  } catch (const std::exception& e) {
    return std::fprintf(stderr, "gridnav: %s\n", e.what()), 2;
  }
}
