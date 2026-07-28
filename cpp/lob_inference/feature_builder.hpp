#pragma once
// C++ mirror of lobdl/features/microstructure.py — MUST stay in sync.
//
// Consumes a stream of 10-level snapshots (the engine's book state after
// each applied event) and produces, per event, the same 40-dim stationary
// book grid and 14 engineered microstructure features the Python pipeline
// trains on.  All internal arithmetic is double precision (as in NumPy),
// cast to float at the end; parity with the Parquet features is verified
// by scripts/check_cpp_parity.py to ~1e-5.

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lobdl {

constexpr double kTick = 1e7;  // $0.01 in 1e-9 fixed point
constexpr int kGrid = 40;
constexpr int kEng = 14;
constexpr int kOfiWindows[3] = {10, 50, 100};
constexpr int kRetWindows[3] = {10, 50, 100};
constexpr int kMaxWindow = 100;

struct Snapshot10 {
  std::uint64_t ts;                 // ns since epoch
  std::array<double, 10> bid_px, ask_px;  // 1e-9 fixed point
  std::array<double, 10> bid_sz, ask_sz;
};

struct FeatureRow {
  std::array<float, kGrid> grid;
  std::array<float, kEng> eng;
  double mid = 0.0;
};

namespace detail {
// Rolling sum over the last <=W contributions (partial at the start),
// matching numpy cumsum-based _rolling_sum_past.
class RollingSum {
 public:
  explicit RollingSum(int w) : w_(w), buf_(static_cast<std::size_t>(w), 0.0) {}
  double push(double x) {
    sum_ += x;
    if (count_ >= w_) sum_ -= buf_[static_cast<std::size_t>(count_ % w_)];
    buf_[static_cast<std::size_t>(count_ % w_)] = x;
    ++count_;
    return sum_;
  }
 private:
  int w_;
  long long count_ = 0;
  double sum_ = 0.0;
  std::vector<double> buf_;
};

inline double signed_log(double x) {
  return (x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0)) * std::log1p(std::fabs(x));
}

// Cont-Kukanov-Stoikov event contribution at one level.
inline double ofi_contrib(double px_t, double px_p, double sz_t, double sz_p, bool is_bid) {
  bool up = px_t > px_p, dn = px_t < px_p;
  if (!is_bid) std::swap(up, dn);  // for asks, LOWER price = more aggressive
  if (up) return sz_t;
  if (dn) return -sz_p;
  return sz_t - sz_p;
}
}  // namespace detail

class FeatureBuilder {
 public:
  FeatureBuilder()
      : ofi_sums_{detail::RollingSum(10), detail::RollingSum(50), detail::RollingSum(100)},
        mlofi_sums_{detail::RollingSum(10), detail::RollingSum(50), detail::RollingSum(100)},
        logmid_ring_(kMaxWindow + 1, 0.0) {}

  // Feed the post-event book snapshot; returns the feature row for this event.
  FeatureRow update(const Snapshot10& s) {
    FeatureRow out{};
    const double bb = s.bid_px[0], ba = s.ask_px[0];
    const double bbs = s.bid_sz[0], bas = s.ask_sz[0];
    const double mid = (bb + ba) / 2.0;
    out.mid = mid;

    // ---- grid: [ask_px_off 0..9, ask_sz, bid_px_off, bid_sz] ----
    for (int i = 0; i < 10; ++i) {
      out.grid[static_cast<std::size_t>(i)] = static_cast<float>((s.ask_px[static_cast<std::size_t>(i)] - mid) / kTick);
      out.grid[static_cast<std::size_t>(10 + i)] = static_cast<float>(std::log1p(s.ask_sz[static_cast<std::size_t>(i)]));
      out.grid[static_cast<std::size_t>(20 + i)] = static_cast<float>((s.bid_px[static_cast<std::size_t>(i)] - mid) / kTick);
      out.grid[static_cast<std::size_t>(30 + i)] = static_cast<float>(std::log1p(s.bid_sz[static_cast<std::size_t>(i)]));
    }

    // ---- engineered scalars ----
    const double spread_ticks = (ba - bb) / kTick;
    const double denom_l1 = (bbs + bas) > 0 ? (bbs + bas) : 1.0;
    const double micro = (bb * bas + ba * bbs) / denom_l1;
    const double micro_off = (micro - mid) / kTick;
    const double imb_l1 = (bbs - bas) / denom_l1;
    double tb = 0, ta = 0;
    for (int i = 0; i < 10; ++i) { tb += s.bid_sz[static_cast<std::size_t>(i)]; ta += s.ask_sz[static_cast<std::size_t>(i)]; }
    const double imb_l10 = (tb - ta) / ((tb + ta) > 0 ? (tb + ta) : 1.0);

    // ---- OFI (0 for the very first row, as in Python) ----
    double ofi_l1 = 0.0, mlofi = 0.0;
    if (n_ > 0) {
      ofi_l1 = detail::ofi_contrib(bb, prev_.bid_px[0], bbs, prev_.bid_sz[0], true) -
               detail::ofi_contrib(ba, prev_.ask_px[0], bas, prev_.ask_sz[0], false);
      for (int i = 0; i < 10; ++i) {
        const auto j = static_cast<std::size_t>(i);
        mlofi += detail::ofi_contrib(s.bid_px[j], prev_.bid_px[j], s.bid_sz[j], prev_.bid_sz[j], true) -
                 detail::ofi_contrib(s.ask_px[j], prev_.ask_px[j], s.ask_sz[j], prev_.ask_sz[j], false);
      }
    }
    double ofi_cols[3], mlofi_cols[3];
    for (int k = 0; k < 3; ++k) {
      ofi_cols[k] = detail::signed_log(ofi_sums_[static_cast<std::size_t>(k)].push(ofi_l1));
      mlofi_cols[k] = detail::signed_log(mlofi_sums_[static_cast<std::size_t>(k)].push(mlofi));
    }

    // ---- short log-mid returns (bp): r[t<w] = logmid[t] - logmid[0] ----
    const double logmid = std::log(mid);
    if (n_ == 0) logmid0_ = logmid;
    logmid_ring_[static_cast<std::size_t>(n_ % (kMaxWindow + 1))] = logmid;
    double ret_cols[3];
    for (int k = 0; k < 3; ++k) {
      const int w = kRetWindows[k];
      const double base = (n_ >= w)
          ? logmid_ring_[static_cast<std::size_t>((n_ - w) % (kMaxWindow + 1))]
          : logmid0_;
      ret_cols[k] = (logmid - base) * 1e4;
    }

    // ---- event spacing (ms) ----
    double log_dt = 0.0;
    if (n_ > 0) {
      // int64 subtraction first: ns-epoch doubles would lose precision
      const double dt_ms =
          static_cast<double>(static_cast<std::int64_t>(s.ts - prev_ts_)) / 1e6;
      log_dt = std::log1p(dt_ms > 0 ? dt_ms : 0.0);
    }

    const double eng[kEng] = {spread_ticks, micro_off,   imb_l1,      imb_l10,
                              ofi_cols[0],  ofi_cols[1], ofi_cols[2], mlofi_cols[0],
                              mlofi_cols[1], mlofi_cols[2], ret_cols[0], ret_cols[1],
                              ret_cols[2],  log_dt};
    for (int k = 0; k < kEng; ++k) out.eng[static_cast<std::size_t>(k)] = static_cast<float>(eng[k]);

    prev_ = s;
    prev_ts_ = s.ts;
    ++n_;
    return out;
  }

  long long rows_seen() const { return n_; }

 private:
  long long n_ = 0;
  Snapshot10 prev_{};
  std::uint64_t prev_ts_ = 0;
  std::array<detail::RollingSum, 3> ofi_sums_;
  std::array<detail::RollingSum, 3> mlofi_sums_;
  std::vector<double> logmid_ring_;
  double logmid0_ = 0.0;
};

}  // namespace lobdl
