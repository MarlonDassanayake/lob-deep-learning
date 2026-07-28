// run_live_inference — run the trained model inside the C++ engine.
//
// Replays a Databento DBN MBO file through the limit-order-book
// engine; after each applied event the engine's live 10-level book state is
// turned into the model's features (feature_builder.hpp, mirroring the
// Python pipeline), normalised with the training-window statistics, and fed
// to the trained CNN-LSTM (TorchScript, LibTorch) which predicts the
// short-term mid-price direction {down, flat, up}.
//
// Usage:
//   run_live_inference <mbo.dbn> <model.ts> <model_meta.txt>
//       [--stride N]      run the model every N events (default 100)
//       [--limit M]       stop after M inferences (default: all)
//       [--skip-first-s S]  warm-up drop, must match the Python config (60)
//       [--csv out.csv]   dump ts,row,logits,pred for the parity check
//
// Prints prediction counts and per-inference latency percentiles.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/script.h>

#include "lob/dbn.hpp"
#include "lob/order_book.hpp"
#include "lob/replay.hpp"
#include "lob/types.hpp"

#include "feature_builder.hpp"

namespace {

struct Meta {
  int seq_len = 100;
  int n_eng = lobdl::kEng;
  double alpha = 0.0;
  std::vector<float> grid_mean, grid_std, eng_mean, eng_std;
};

Meta load_meta(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (!f) throw std::runtime_error("cannot open " + path);
  Meta m;
  char name[64];
  auto read_vec = [&](std::vector<float>& v, int n) {
    v.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
      if (std::fscanf(f, "%f", &v[static_cast<std::size_t>(i)]) != 1)
        throw std::runtime_error("bad meta vector " + std::string(name));
  };
  while (std::fscanf(f, "%63s", name) == 1) {
    if (!std::strcmp(name, "seq_len")) { if (std::fscanf(f, "%d", &m.seq_len) != 1) break; }
    else if (!std::strcmp(name, "n_eng")) { if (std::fscanf(f, "%d", &m.n_eng) != 1) break; }
    else if (!std::strcmp(name, "alpha")) { if (std::fscanf(f, "%lf", &m.alpha) != 1) break; }
    else if (!std::strcmp(name, "grid_mean")) read_vec(m.grid_mean, lobdl::kGrid);
    else if (!std::strcmp(name, "grid_std")) read_vec(m.grid_std, lobdl::kGrid);
    else if (!std::strcmp(name, "eng_mean")) read_vec(m.eng_mean, m.n_eng);
    else if (!std::strcmp(name, "eng_std")) read_vec(m.eng_std, m.n_eng);
  }
  std::fclose(f);
  if (m.n_eng != lobdl::kEng)
    throw std::runtime_error("meta n_eng does not match this build's feature set");
  if (m.grid_mean.size() != lobdl::kGrid || m.eng_mean.size() != static_cast<std::size_t>(m.n_eng))
    throw std::runtime_error("incomplete meta file " + path);
  return m;
}

// Collect the top n occupied levels on one side (same as cpp/dump_snapshots).
template <class Book>
int top_levels(const Book& book, lob::Side side, int n, double* px, double* sz,
               int max_scan = 8192) {
  int found = 0;
  lob::Tick t = side == lob::Side::Bid ? book.best_bid() : book.best_ask();
  if (t == lob::kInvalidTick) return 0;
  const int dir = side == lob::Side::Bid ? -1 : +1;
  for (int steps = 0; steps < max_scan && found < n && book.valid_tick(t);
       ++steps, t += dir) {
    const lob::Qty q = book.depth_at(side, t);
    if (q > 0) {
      px[found] = static_cast<double>(book.to_price(t));
      sz[found] = static_cast<double>(q);
      ++found;
    }
  }
  return found;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s <mbo.dbn> <model.ts> <model_meta.txt> "
                 "[--stride N] [--limit M] [--skip-first-s S] [--csv out.csv]\n",
                 argv[0]);
    return 2;
  }
  const std::string mbo_path = argv[1], model_path = argv[2], meta_path = argv[3];
  long stride = 100, limit = -1;
  double skip_first_s = 60.0;
  std::string csv_path;
  for (int i = 4; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--stride")) stride = std::atol(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--limit")) limit = std::atol(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--skip-first-s")) skip_first_s = std::atof(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--csv")) csv_path = argv[i + 1];
  }

  const Meta meta = load_meta(meta_path);
  torch::jit::script::Module model = torch::jit::load(model_path);
  model.eval();
  torch::NoGradGuard no_grad;

  lob::dbn::Reader reader(mbo_path);
  lob::NullSink sink;
  lob::BookConfig cfg;
  lob::OrderBook<lob::NullSink> book(cfg, sink);
  lob::ReplayStats st;
  lobdl::FeatureBuilder fb;

  const int T = meta.seq_len, E = meta.n_eng;
  // ring buffer of normalised feature rows
  std::vector<float> grid_ring(static_cast<std::size_t>(T) * lobdl::kGrid, 0.f);
  std::vector<float> eng_ring(static_cast<std::size_t>(T) * static_cast<std::size_t>(E), 0.f);
  long long row = -1;  // index of the current feature row (post warm-up)

  torch::Tensor g_in = torch::empty({1, 1, T, lobdl::kGrid});
  torch::Tensor x_in = torch::empty({1, T, E});

  std::FILE* csv = nullptr;
  if (!csv_path.empty()) {
    csv = std::fopen(csv_path.c_str(), "w");
    std::fprintf(csv, "row,ts,logit_down,logit_flat,logit_up,pred\n");
  }

  std::uint64_t t0 = 0;
  const std::uint64_t skip_ns = static_cast<std::uint64_t>(skip_first_s * 1e9);
  long long n_inf = 0, counts[3] = {0, 0, 0};
  std::vector<double> lat_us;
  lat_us.reserve(1 << 16);

  const lob::dbn::RecordHeader* hd;
  while ((hd = reader.next()) != nullptr) {
    const auto* m = lob::dbn::Reader::as_mbo(hd);
    if (m == nullptr) continue;
    if (!lob::apply_mbo(book, *m, st)) continue;

    lobdl::Snapshot10 snap{};
    snap.ts = m->hd.ts_event;
    const int nb = top_levels(book, lob::Side::Bid, 10, snap.bid_px.data(), snap.bid_sz.data());
    const int na = top_levels(book, lob::Side::Ask, 10, snap.ask_px.data(), snap.ask_sz.data());
    if (nb < 10 || na < 10) continue;          // same filter as dump_snapshots
    if (t0 == 0) t0 = snap.ts;
    if (snap.ts < t0 + skip_ns) continue;      // same warm-up drop as Python

    const lobdl::FeatureRow fr = fb.update(snap);
    ++row;
    float* g = &grid_ring[static_cast<std::size_t>(row % T) * lobdl::kGrid];
    float* x = &eng_ring[static_cast<std::size_t>(row % T) * static_cast<std::size_t>(E)];
    for (int j = 0; j < lobdl::kGrid; ++j)
      g[j] = (fr.grid[static_cast<std::size_t>(j)] - meta.grid_mean[static_cast<std::size_t>(j)]) / meta.grid_std[static_cast<std::size_t>(j)];
    for (int j = 0; j < E; ++j)
      x[j] = (fr.eng[static_cast<std::size_t>(j)] - meta.eng_mean[static_cast<std::size_t>(j)]) / meta.eng_std[static_cast<std::size_t>(j)];

    if (row + 1 < T || (row + 1 - T) % stride != 0) continue;

    // assemble chronological window ending at `row`
    float* gd = g_in.data_ptr<float>();
    float* xd = x_in.data_ptr<float>();
    for (int k = 0; k < T; ++k) {
      const long long r = row - T + 1 + k;
      std::memcpy(gd + static_cast<std::size_t>(k) * lobdl::kGrid,
                  &grid_ring[static_cast<std::size_t>(r % T) * lobdl::kGrid],
                  sizeof(float) * lobdl::kGrid);
      std::memcpy(xd + static_cast<std::size_t>(k) * static_cast<std::size_t>(E),
                  &eng_ring[static_cast<std::size_t>(r % T) * static_cast<std::size_t>(E)],
                  sizeof(float) * static_cast<std::size_t>(E));
    }

    const auto t_start = std::chrono::steady_clock::now();
    torch::Tensor logits = model.forward({g_in, x_in}).toTensor();
    const auto t_end = std::chrono::steady_clock::now();
    lat_us.push_back(std::chrono::duration<double, std::micro>(t_end - t_start).count());

    const auto acc = logits.accessor<float, 2>();
    int pred = 0;
    for (int c = 1; c < 3; ++c)
      if (acc[0][c] > acc[0][pred]) pred = c;
    ++counts[pred];
    ++n_inf;
    if (csv)
      std::fprintf(csv, "%lld,%llu,%.6f,%.6f,%.6f,%d\n", row,
                   (unsigned long long)snap.ts, acc[0][0], acc[0][1], acc[0][2], pred);
    if (limit > 0 && n_inf >= limit) break;
  }
  if (csv) std::fclose(csv);

  std::sort(lat_us.begin(), lat_us.end());
  auto pct = [&](double p) {
    if (lat_us.empty()) return 0.0;
    return lat_us[std::min(lat_us.size() - 1,
                           static_cast<std::size_t>(p * static_cast<double>(lat_us.size())))];
  };
  std::fprintf(stderr,
               "feature rows            : %lld\n"
               "inferences              : %lld (stride %ld)\n"
               "predictions down/flat/up: %lld / %lld / %lld\n"
               "latency us  p50/p90/p99 : %.0f / %.0f / %.0f\n",
               row + 1, n_inf, stride, counts[0], counts[1], counts[2],
               pct(0.50), pct(0.90), pct(0.99));
  return 0;
}
