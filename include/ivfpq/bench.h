// Benchmark scoring shared by the exact baseline and the ADC search tool:
// nearest-rank latency percentiles and Recall@k against the exact ground truth.
// Keeping one implementation is what makes their numbers comparable.
#pragma once

#include <cstdint>

#include "ivfpq/dataset.h"
#include "ivfpq/topk.h"

namespace ivfpq {

// Nearest-rank percentile over an ascending sample array (in nanoseconds).
double percentile_ms(const uint64_t* sorted_ns, uint64_t count, double fraction) noexcept;

struct LatencyStats {
  uint64_t queries = 0;
  double total_ms = 0.0;
  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double p99_ms = 0.0;
  double qps = 0.0;
};

// `latency_ns` must be sorted ascending; it is sorted in place by the callers.
LatencyStats latency_stats(const uint64_t* latency_ns, uint64_t nq, uint64_t total_ns) noexcept;

// Scores one sorted top-k set against one ground-truth row and returns the
// number of hits. `max_abs_err`/`max_rel_err` are updated with the distance
// error of every hit (may be null, e.g. for approximate distances).
uint32_t score_query(const TopK& topk, const GroundTruth& gt, uint64_t query, uint32_t k,
                     double* max_abs_err, double* max_rel_err) noexcept;

// FNV-1a over the retained ids in ascending order. A hit count alone cannot
// tell two different retained sets apart (swapping a true neighbour for an
// out-of-truth vector at the same distance leaves it unchanged), so the
// acceptance compares this value query by query against the numpy oracle.
uint64_t retained_ids_checksum(const TopK& topk) noexcept;

struct RecallStats {
  uint64_t hits = 0;
  uint64_t total = 0;
  double min = 1.0;
  uint64_t perfect = 0;
  double max_abs_dist_err = 0.0;
  double max_rel_dist_err = 0.0;
};

void accumulate_recall(RecallStats* stats, uint32_t hits, uint32_t k) noexcept;

inline double mean_recall(const RecallStats& stats) noexcept {
  return stats.total == 0 ? 0.0
                         : static_cast<double>(stats.hits) / static_cast<double>(stats.total);
}

}  // namespace ivfpq
