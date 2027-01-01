// Parsing without allocation: every field is a view into the read buffer.
#pragma once
#include <array>
#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace tick {

struct Row {
  std::string_view symbol;
  std::int64_t seq = 0;
  std::int64_t ts_ns = 0;
  std::int64_t price = 0;  // ten-thousandths of a dollar, so prices never pass through floating point
  std::int64_t size = 0;
};

inline std::optional<std::int64_t> integer(std::string_view s) {
  std::int64_t v = 0;
  const char* end = s.data() + s.size();
  const auto r = std::from_chars(s.data(), end, v);
  if (r.ec != std::errc{} || r.ptr != end) return std::nullopt;
  return v;
}

// "101.25" -> 1012500. At most four decimals; anything else is malformed, not rounded.
inline std::optional<std::int64_t> fixed4(std::string_view s) {
  const bool negative = !s.empty() && s.front() == '-';
  if (negative) s.remove_prefix(1);
  const std::size_t dot = s.find('.');
  const std::string_view whole = s.substr(0, dot);
  const std::string_view part = dot == std::string_view::npos ? std::string_view{} : s.substr(dot + 1);
  if (whole.empty() || part.size() > 4 || (dot != std::string_view::npos && part.empty())) return std::nullopt;
  std::int64_t v = 0;
  const auto push = [&v](char c) {
    if (c < '0' || c > '9' || v > (std::numeric_limits<std::int64_t>::max() - (c - '0')) / 10) return false;
    v = v * 10 + (c - '0');
    return true;
  };
  for (char c : whole) if (!push(c)) return std::nullopt;
  for (std::size_t i = 0; i < 4; ++i) if (!push(i < part.size() ? part[i] : '0')) return std::nullopt;
  return negative ? -v : v;
}

inline std::optional<Row> parse(std::string_view line) {
  std::array<std::string_view, 5> f;
  std::size_t n = 0;
  while (true) {
    const std::size_t comma = line.find(',');
    if (n == f.size()) return std::nullopt;
    f[n++] = line.substr(0, comma);
    if (comma == std::string_view::npos) break;
    line.remove_prefix(comma + 1);
  }
  if (n != f.size() || f[0].empty()) return std::nullopt;
  const auto seq = integer(f[1]), ts = integer(f[2]), price = fixed4(f[3]), size = integer(f[4]);
  if (!seq || !ts || !price || !size) return std::nullopt;
  if (*seq < 0 || *ts < 0) return std::nullopt;  // also keeps every later difference inside 64 bits
  return Row{f[0], *seq, *ts, *price, *size};
}

}  // namespace tick
