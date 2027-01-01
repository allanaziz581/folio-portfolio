// The rules. One pass; memory grows with the number of symbols, never with the number of rows.
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>

#include "parse.hpp"

namespace tick {

enum class Kind { malformed, bad_value, duplicate, late, gap, time_reversal };

inline const char* name(Kind k) {
  switch (k) {
    case Kind::malformed: return "malformed";
    case Kind::bad_value: return "bad_value";
    case Kind::duplicate: return "duplicate";
    case Kind::late: return "late";
    case Kind::gap: return "gap";
    case Kind::time_reversal: return "time_reversal";
  }
  return "unknown";
}

class Auditor {
 public:
  using Sink = std::function<void(std::uint64_t row, std::string_view symbol, Kind, std::int64_t detail)>;
  explicit Auditor(Sink sink) : sink_(std::move(sink)) {}

  void line(std::uint64_t row, std::string_view text) {
    const auto r = parse(text);
    if (!r) return sink_(row, {}, Kind::malformed, 0);
    if (r->price <= 0 || r->size <= 0) sink_(row, r->symbol, Kind::bad_value, 0);
    State* s = find(r->symbol);
    if (!s) {
      symbols_.emplace(std::string(r->symbol), State{r->seq, r->ts_ns});
      last_ = nullptr;  // a new symbol may move the table
      return;
    }
    if (r->seq == s->seq) return sink_(row, r->symbol, Kind::duplicate, r->seq);
    if (r->seq < s->seq) return sink_(row, r->symbol, Kind::late, s->seq - r->seq);
    if (r->seq - s->seq > 1) sink_(row, r->symbol, Kind::gap, r->seq - s->seq - 1);
    if (r->ts_ns < s->ts_ns) sink_(row, r->symbol, Kind::time_reversal, s->ts_ns - r->ts_ns);
    s->seq = r->seq;
    s->ts_ns = std::max(s->ts_ns, r->ts_ns);
  }

  std::size_t symbols() const { return symbols_.size(); }

 private:
  struct State { std::int64_t seq, ts_ns; };

  State* find(std::string_view symbol) {
    if (last_ && last_->first == symbol) return &last_->second;
    key_.assign(symbol);  // reuses its buffer; C++17 maps cannot look up a string_view
    const auto it = symbols_.find(key_);
    if (it == symbols_.end()) return nullptr;
    last_ = &*it;
    return &it->second;
  }

  Sink sink_;
  std::unordered_map<std::string, State> symbols_;
  std::pair<const std::string, State>* last_ = nullptr;
  std::string key_;
};

}  // namespace tick
