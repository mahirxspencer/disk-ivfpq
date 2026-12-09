#include "ivfpq/bench.h"

#include <cmath>

#include "ivfpq/format.h"

namespace ivfpq {

double percentile_ms(const uint64_t* sorted_ns, uint64_t count, double fraction) noexcept {
  if (count == 0) {
    return 0.0;
  }
  const double scaled = fraction * static_cast<double>(count);
  uint64_t rank = static_cast<uint64_t>(scaled);
  if (static_cast<double>(rank) < scaled) {
    ++rank;
  }
  if (rank == 0) {
    rank = 1;
  }
  if (rank > count) {
    rank = count;
  }
  return static_cast<double>(sorted_ns[rank - 1]) / 1e6;
}

LatencyStats latency_stats(const uint64_t* latency_ns, uint64_t nq, uint64_t total_ns) noexcept {
  LatencyStats stats;
  stats.queries = nq;
  stats.total_ms = static_cast<double>(total_ns) / 1e6;
  stats.mean_ms = nq == 0 ? 0.0
                          : static_cast<double>(total_ns) / static_cast<double>(nq) / 1e6;
  stats.p50_ms = percentile_ms(latency_ns, nq, 0.50);
  stats.p99_ms = percentile_ms(latency_ns, nq, 0.99);
  stats.qps = static_cast<double>(nq) / (static_cast<double>(total_ns) / 1e9 + 1e-12);
  return stats;
}

uint32_t score_query(const TopK& topk, const GroundTruth& gt, uint64_t query, uint32_t k,
                     double* max_abs_err, double* max_rel_err) noexcept {
  const uint32_t* gt_ids = gt.ids_for(query);
  const float* gt_dists = gt.dists_for(query);
  uint32_t hits = 0;
  // Only retained slots exist: a sparse posting list can hold fewer than k
  // candidates, and reading the remaining slots would read stale entries from
  // the earlier cluster set. Recall@k still divides by k, so an absent
  // neighbour is a miss.
  const uint32_t retained = topk.size() < k ? topk.size() : k;
  for (uint32_t i = 0; i < retained; ++i) {
    const Candidate candidate = topk.data()[i];
    for (uint32_t j = 0; j < k; ++j) {
      if (candidate.id != gt_ids[j]) {
        continue;
      }
      ++hits;
      if (max_abs_err != nullptr) {
        const double got = static_cast<double>(candidate.dist2);
        const double want = static_cast<double>(gt_dists[j]);
        const double abs_err = std::fabs(got - want);
        const double magnitude = std::fabs(want) > 1e-12 ? std::fabs(want) : 1e-12;
        if (abs_err > *max_abs_err) {
          *max_abs_err = abs_err;
        }
        if (max_rel_err != nullptr && abs_err / magnitude > *max_rel_err) {
          *max_rel_err = abs_err / magnitude;
        }
      }
      break;
    }
  }
  return hits;
}

uint64_t retained_ids_checksum(const TopK& topk) noexcept {
  uint32_t ids[kMaxTopK];
  const uint32_t retained = topk.size() < kMaxTopK ? topk.size() : kMaxTopK;
  for (uint32_t i = 0; i < retained; ++i) {
    const uint32_t value = topk.data()[i].id;
    uint32_t j = i;
    while (j > 0 && ids[j - 1] > value) {
      ids[j] = ids[j - 1];
      --j;
    }
    ids[j] = value;
  }
  uint64_t hash = 14695981039346656037ULL;
  for (uint32_t i = 0; i < retained; ++i) {
    hash = (hash ^ ids[i]) * 1099511628211ULL;
  }
  return hash;
}

void accumulate_recall(RecallStats* stats, uint32_t hits, uint32_t k) noexcept {
  if (hits < k) {
    const double recall = static_cast<double>(hits) / static_cast<double>(k);
    if (recall < stats->min) {
      stats->min = recall;
    }
  }
  if (hits == k) {
    ++stats->perfect;
  }
  stats->hits += hits;
  stats->total += k;
}

}  // namespace ivfpq
