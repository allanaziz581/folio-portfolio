// tickcheck FILE [--issues OUT.csv]   ("-" reads standard input)
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "audit.hpp"

namespace {
struct Close { void operator()(std::FILE* f) const { if (f && f != stdin) std::fclose(f); } };
using File = std::unique_ptr<std::FILE, Close>;

// Calls fn(line) for each line, holding one buffer that grows only for a longer line.
template <class F> bool lines(std::FILE* in, F fn) {
  std::vector<char> buf(1 << 20);
  std::size_t have = 0;
  while (true) {
    const std::size_t got = std::fread(buf.data() + have, 1, buf.size() - have, in);
    if (got == 0) break;
    const std::size_t end = have + got;
    std::size_t start = 0;
    while (const void* p = std::memchr(buf.data() + start, '\n', end - start)) {
      const std::size_t stop = static_cast<std::size_t>(static_cast<const char*>(p) - buf.data());
      fn(std::string_view(buf.data() + start, stop - start));
      start = stop + 1;
      if (start == end) break;
    }
    have = end - start;
    std::memmove(buf.data(), buf.data() + start, have);
    if (have == buf.size()) buf.resize(buf.size() * 2);
  }
  if (have) fn(std::string_view(buf.data(), have));
  return !std::ferror(in);
}
}  // namespace

int main(int argc, char** argv) {
  const char* path = nullptr;
  const char* out = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--issues") && i + 1 < argc) out = argv[++i];
    else if (!path) path = argv[i];
    else path = nullptr, i = argc;
  }
  if (!path) return std::fprintf(stderr, "usage: tickcheck FILE|- [--issues OUT.csv]\n"), 2;
  File in(std::strcmp(path, "-") ? std::fopen(path, "rb") : stdin);
  if (!in) return std::perror(path), 2;
  File issues(out ? std::fopen(out, "wb") : nullptr);
  if (out && !issues) return std::perror(out), 2;
  if (issues) std::fputs("row,symbol,kind,detail\n", issues.get());

  std::array<std::uint64_t, 6> count{};
  tick::Auditor audit([&](std::uint64_t row, std::string_view symbol, tick::Kind k, std::int64_t detail) {
    ++count[static_cast<std::size_t>(k)];
    if (issues) std::fprintf(issues.get(), "%llu,%.*s,%s,%lld\n", static_cast<unsigned long long>(row), static_cast<int>(symbol.size()), symbol.data(), tick::name(k), static_cast<long long>(detail));
  });
  std::uint64_t row = 0;
  const bool ok = lines(in.get(), [&](std::string_view s) {
    if (!s.empty() && s.back() == '\r') s.remove_suffix(1);
    if (row++ > 0) audit.line(row - 1, s);  // row 0 is the header
  });
  if (!ok) return std::perror(path), 2;

  std::printf("{\"rows\": %llu, \"symbols\": %zu", static_cast<unsigned long long>(row ? row - 1 : 0), audit.symbols());
  for (std::size_t i = 0; i < count.size(); ++i) std::printf(", \"%s\": %llu", tick::name(static_cast<tick::Kind>(i)), static_cast<unsigned long long>(count[i]));
  std::puts("}");
}
