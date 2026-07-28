// dump_snapshots — replay a Databento DBN MBO file through the
// limit-order-book engine and emit a 10-level snapshot after every applied
// book event.
//
// The same C++ engine that the matching/replay benchmarks use reconstructs
// the historical book here; its state after each event becomes one training
// row for the PyTorch pipeline.  Keeping book construction in one place
// means the model trains on exactly the book the engine sees at inference.
//
// Output: a flat binary file of fixed 256-byte little-endian rows
// (see SnapshotRow below; parsed in Python by lobdl/data/snapshots.py).
//
// Usage:
//   dump_snapshots <input.mbo.dbn> <output.bin> [--min-levels N]
//
// Rows are emitted only once the book has at least `--min-levels` (default
// 10) occupied levels on BOTH sides, so the warm-up period at the start of
// the file (orders resting from before the file's start time are unknowable
// from an intraday MBO window) is excluded at the source.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "lob/dbn.hpp"
#include "lob/order_book.hpp"
#include "lob/replay.hpp"
#include "lob/types.hpp"

namespace {

#pragma pack(push, 1)
struct SnapshotRow {
  std::uint64_t ts_event;   // ns since epoch (UTC), from the triggering event
  std::uint32_t sequence;   // exchange sequence number of the triggering event
  std::uint8_t  action;     // 'A','C','M','F','T','R'
  std::uint8_t  side;       // 'B','A','N'
  std::uint16_t pad;
  std::int64_t  bid_px[10]; // level 1..10, 1e-9 fixed point; 0 if absent
  std::uint32_t bid_sz[10];
  std::int64_t  ask_px[10];
  std::uint32_t ask_sz[10];
};
#pragma pack(pop)
static_assert(sizeof(SnapshotRow) == 256, "row layout must stay stable");

// Collect the top `n` occupied levels on one side by walking the tick grid
// from the best price outward.  The scan is bounded; AAPL-like books have
// their top 10 levels within a few dozen ticks of the touch.
template <class Book>
int top_levels(const Book& book, lob::Side side, int n, std::int64_t* px,
               std::uint32_t* sz, int max_scan = 8192) {
  int found = 0;
  lob::Tick t = side == lob::Side::Bid ? book.best_bid() : book.best_ask();
  if (t == lob::kInvalidTick) return 0;
  const int dir = side == lob::Side::Bid ? -1 : +1;
  for (int steps = 0; steps < max_scan && found < n && book.valid_tick(t);
       ++steps, t += dir) {
    const lob::Qty q = book.depth_at(side, t);
    if (q > 0) {
      px[found] = book.to_price(t);
      sz[found] = static_cast<std::uint32_t>(q);
      ++found;
    }
  }
  return found;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <input.mbo.dbn> <output.bin> [--min-levels N]\n",
                 argv[0]);
    return 2;
  }
  const std::string in_path  = argv[1];
  const std::string out_path = argv[2];
  int min_levels = 10;
  for (int i = 3; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], "--min-levels") == 0) min_levels = std::atoi(argv[i + 1]);

  lob::dbn::Reader reader(in_path);
  lob::NullSink sink;
  lob::BookConfig cfg; // $0.01 ticks, ladder to $2621.44 — same config as the engine benchmarks
  lob::OrderBook<lob::NullSink> book(cfg, sink);
  lob::ReplayStats st;

  std::FILE* out = std::fopen(out_path.c_str(), "wb");
  if (!out) { std::perror("fopen"); return 1; }
  // Buffered rows to keep fwrite calls large.
  std::vector<SnapshotRow> buf;
  buf.reserve(4096);

  std::uint64_t emitted = 0, seen = 0, warmup_skipped = 0;
  const lob::dbn::RecordHeader* hd;
  while ((hd = reader.next()) != nullptr) {
    const auto* m = lob::dbn::Reader::as_mbo(hd);
    if (m == nullptr) continue;
    ++seen;
    if (!lob::apply_mbo(book, *m, st)) continue;

    SnapshotRow row{};
    row.ts_event = m->hd.ts_event;
    row.sequence = m->sequence;
    row.action   = static_cast<std::uint8_t>(m->action);
    row.side     = static_cast<std::uint8_t>(m->side);
    const int nb = top_levels(book, lob::Side::Bid, 10, row.bid_px, row.bid_sz);
    const int na = top_levels(book, lob::Side::Ask, 10, row.ask_px, row.ask_sz);
    if (nb < min_levels || na < min_levels) { ++warmup_skipped; continue; }

    buf.push_back(row);
    if (buf.size() == buf.capacity()) {
      std::fwrite(buf.data(), sizeof(SnapshotRow), buf.size(), out);
      buf.clear();
    }
    ++emitted;
  }
  if (!buf.empty())
    std::fwrite(buf.data(), sizeof(SnapshotRow), buf.size(), out);
  std::fclose(out);

  std::fprintf(stderr,
               "mbo records seen        : %llu\n"
               "book events applied     : %llu\n"
               "  adds/cancels/modifies : %llu / %llu / %llu\n"
               "  fills/trades/clears   : %llu / %llu / %llu\n"
               "  unknown-order ops     : %llu\n"
               "snapshots emitted       : %llu\n"
               "skipped (<%d levels)    : %llu\n",
               (unsigned long long)seen, (unsigned long long)st.events,
               (unsigned long long)st.adds, (unsigned long long)st.cancels,
               (unsigned long long)st.modifies, (unsigned long long)st.fills,
               (unsigned long long)st.trades, (unsigned long long)st.clears,
               (unsigned long long)st.unknown_order,
               (unsigned long long)emitted, min_levels,
               (unsigned long long)warmup_skipped);
  return 0;
}
