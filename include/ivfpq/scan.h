// Query-parallel benchmark scan shared by `ivfpq_search` and
// `ivfpq_compare`.
//
// `run_scan` partitions the queries into contiguous lane ranges, gives every
// lane its own `SearchWorkspace` (LUT, centroid accumulators, top-k sets) and
// runs the lanes on `threads` workers (the calling thread is lane 0, the rest
// are pthreads with `kWorkerStackBytes` stacks). A shared `ClusterSource`
// serves the lanes; the disk reader pins each lane's current block until that
// lane asks for the next one, so concurrent workers cannot evict a block that
// another worker is still scanning.
//
// The per-query results are independent of the partitioning, so the merged
// report is identical for every thread count: hits and retained-id checksums
// are folded in query order, the scanned count is a sum of integers, and the
// latency table is one sample per query. `search.total_ms` is wall time (what
// QPS divides), while p50/p99 are per-query latencies.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ivfpq/bench.h"
#include "ivfpq/index.h"
#include "ivfpq/kernel.h"
#include "ivfpq/search.h"

namespace ivfpq {

inline constexpr uint64_t kFnvBasis = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime = 1099511628211ULL;

struct ScanConfig {
  uint32_t k = 10;
  uint32_t nprobe = 8;
  Kernel kernel = Kernel::kAvx2;
  uint32_t threads = 1;
  // Run the query set this many times. `search.total_ms` and the per-query
  // latency table are the fastest repetition's; `search.cpu_ms` and
  // `search.cpu_us_per_query` are summed over every repetition, because this
  // platform's CPU clock ticks at 15.6 ms and one short run's CPU time is too
  // coarse to compare. The per-query results are identical every
  // repetition, so the identity keys are unaffected.
  uint32_t repeat = 1;
};

struct ScanResult {
  uint32_t nprobe = 0;
  uint32_t effective_nprobe = 0;
  uint32_t k = 0;
  uint32_t threads = 0;
  uint32_t repeat = 0;
  Kernel kernel = Kernel::kAvx2;
  uint64_t queries = 0;
  uint64_t ntotal = 0;
  uint64_t scanned_vectors = 0;
  uint64_t hits_checksum = kFnvBasis;
  // The retained ids themselves, not only their count: a swap of a true
  // neighbour for an out-of-truth vector at the same distance keeps the count.
  uint64_t retained_checksum = kFnvBasis;
  RecallStats recall;
  LatencyStats latency;  // wall time: what QPS and the thread scaling divide
  // Process CPU time, summed over every repetition. On a shared host, wall
  // time can include descheduling that has nothing to do with the kernel, so
  // the single-thread scalar-vs-AVX2 comparison uses cpu_us_per_query
  // instead; summing repetitions amortizes this platform's coarse CPU clock.
  double cpu_ms = 0.0;
  double cpu_qps = 0.0;
  double cpu_us_per_query = 0.0;
  // 0 when the process CPU clock did not advance at all during the scan:
  // this platform's clock ticks at 15.6 ms, so a very short run reads 0 CPU
  // time, and `search.cpu_ms=0` is then "below the clock", not "fast".
  uint32_t cpu_measured = 0;
};

// Runs every query through `source` and fills `out`. Returns false with a
// message on a usage error, an allocation/thread-creation failure or an I/O
// error from the source. `source` must stay alive for the duration.
bool run_scan(ClusterSource& source, const VectorSet& queries, const GroundTruth& gt,
              const ScanConfig& config, ScanResult* out, char* err,
              size_t err_cap) noexcept;

// The `search.*` key block, one owner for both tools.
void print_scan_keys(const ScanResult& result) noexcept;

}  // namespace ivfpq
