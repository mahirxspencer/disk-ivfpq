#include "ivfpq/scan.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include <pthread.h>

#include "ivfpq/clock.h"
#include "ivfpq/io.h"

namespace ivfpq {
namespace {

constexpr size_t kWorkerErrCap = 512;

// Process CPU time (all threads), which excludes time spent descheduled.
uint64_t cpu_now_ns() noexcept {
  struct timespec ts {};
  if (::clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) {
    return now_ns();
  }
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(ts.tv_nsec);
}

struct WorkerArgs {
  ClusterSource* source = nullptr;
  const VectorSet* queries = nullptr;
  const GroundTruth* gt = nullptr;
  SearchConfig search;
  Kernel kernel = Kernel::kAvx2;
  uint32_t lane = 0;
  uint32_t probes = 0;
  uint64_t begin = 0;
  uint64_t end = 0;
  uint64_t* latency_ns = nullptr;
  uint32_t* hits = nullptr;
  uint64_t* retained = nullptr;
  uint64_t* scanned = nullptr;
  std::atomic<uint32_t>* failed = nullptr;  // lane + 1 of the first failure, 0 = none
  char err[kWorkerErrCap] = {};
};

void record_failure(WorkerArgs* worker, const char* message) noexcept {
  std::snprintf(worker->err, sizeof(worker->err), "%s", message);
  uint32_t expected = 0;
  worker->failed->compare_exchange_strong(expected, worker->lane + 1);
}

void* worker_main(void* raw) noexcept {
  WorkerArgs* worker = static_cast<WorkerArgs*>(raw);
  SearchWorkspace workspace(worker->probes, worker->search.k, worker->lane);
  char err[kWorkerErrCap] = {};
  if (!prepare_search(*worker->source, worker->search, &workspace, err, sizeof(err))) {
    record_failure(worker, err);
    return nullptr;
  }
  for (uint64_t q = worker->begin; q < worker->end; ++q) {
    if (worker->failed->load(std::memory_order_relaxed) != 0) {
      return nullptr;
    }
    const uint64_t started_ns = now_ns();
    if (!search_query_adc(*worker->source, worker->queries->row(q), worker->search,
                          worker->kernel, &workspace, err, sizeof(err))) {
      record_failure(worker, err);
      return nullptr;
    }
    worker->latency_ns[q] = now_ns() - started_ns;
    worker->scanned[q] = probed_vectors(*worker->source, workspace);
    worker->hits[q] = score_query(workspace.topk, *worker->gt, q, worker->search.k, nullptr,
                                  nullptr);
    worker->retained[q] = retained_ids_checksum(workspace.topk);
    workspace.topk.reset();
  }
  return nullptr;
}

}  // namespace

bool run_scan(ClusterSource& source, const VectorSet& queries, const GroundTruth& gt,
              const ScanConfig& config, ScanResult* out, char* err,
              size_t err_cap) noexcept {
  *out = ScanResult{};
  if (config.threads == 0 || config.threads > kMaxSearchThreads) {
    set_error(err, err_cap, "--threads must be in 1..%u", kMaxSearchThreads);
    return false;
  }
  if (config.repeat == 0 || config.repeat > 10000) {
    set_error(err, err_cap, "--repeat must be in 1..10000");
    return false;
  }
  if (config.k == 0 || config.k > kMaxTopK) {
    set_error(err, err_cap, "--k must be in 1..%u", kMaxTopK);
    return false;
  }
  const uint32_t probes = config.nprobe < source.nlist() ? config.nprobe : source.nlist();
  if (probes == 0) {
    set_error(err, err_cap, "--nprobe must be >= 1");
    return false;
  }
  const uint64_t nq = queries.ntotal;
  if (nq == 0) {
    set_error(err, err_cap, "the query set is empty");
    return false;
  }

  AlignedBuf<uint64_t> latency_ns = alloc_aligned<uint64_t>(static_cast<size_t>(nq));
  AlignedBuf<uint32_t> hits = alloc_aligned<uint32_t>(static_cast<size_t>(nq));
  AlignedBuf<uint64_t> retained = alloc_aligned<uint64_t>(static_cast<size_t>(nq));
  AlignedBuf<uint64_t> scanned = alloc_aligned<uint64_t>(static_cast<size_t>(nq));
  AlignedBuf<uint64_t> best_latency_ns = alloc_aligned<uint64_t>(static_cast<size_t>(nq));
  if (!latency_ns || !hits || !retained || !scanned || !best_latency_ns) {
    set_error(err, err_cap, "cannot allocate the per-query result tables (%llu queries)",
              static_cast<unsigned long long>(nq));
    return false;
  }

  const uint32_t workers = static_cast<uint32_t>(
      std::min<uint64_t>(config.threads, std::min<uint64_t>(nq, kMaxSearchThreads)));
  WorkerArgs* args =
      static_cast<WorkerArgs*>(std::calloc(workers, sizeof(WorkerArgs)));
  if (args == nullptr) {
    set_error(err, err_cap, "cannot allocate %u worker contexts", workers);
    return false;
  }
  std::atomic<uint32_t> failed{0};
  for (uint32_t lane = 0; lane < workers; ++lane) {
    WorkerArgs& worker = args[lane];
    worker.source = &source;
    worker.queries = &queries;
    worker.gt = &gt;
    worker.search = SearchConfig{config.k, config.nprobe};
    worker.kernel = config.kernel;
    worker.lane = lane;
    worker.probes = probes;
    worker.begin = nq * lane / workers;
    worker.end = nq * (lane + 1) / workers;
    worker.latency_ns = latency_ns.get();
    worker.hits = hits.get();
    worker.retained = retained.get();
    worker.scanned = scanned.get();
    worker.failed = &failed;
  }

  uint64_t best_ns = 0;
  uint64_t cpu_total_ns = 0;
  uint32_t failed_lane = 0;
  bool pool_ok = true;
  for (uint32_t repetition = 0; repetition < config.repeat; ++repetition) {
    failed.store(0, std::memory_order_relaxed);
    pthread_t threads[kMaxSearchThreads] = {};
    bool started[kMaxSearchThreads] = {};
    if (workers > 1) {
      pthread_attr_t attr;
      if (pthread_attr_init(&attr) != 0 ||
          pthread_attr_setstacksize(&attr, static_cast<size_t>(kWorkerStackBytes)) != 0) {
        std::free(args);
        set_error(err, err_cap, "cannot configure %llu-byte worker stacks",
                  static_cast<unsigned long long>(kWorkerStackBytes));
        return false;
      }
      for (uint32_t lane = 1; lane < workers; ++lane) {
        if (pthread_create(&threads[lane], &attr, worker_main, &args[lane]) != 0) {
          pool_ok = false;
          break;
        }
        started[lane] = true;
      }
      pthread_attr_destroy(&attr);
    }

    const uint64_t started_ns = now_ns();
    const uint64_t cpu_started_ns = cpu_now_ns();
    if (pool_ok) {
      worker_main(&args[0]);
    }
    for (uint32_t lane = 1; lane < workers; ++lane) {
      if (started[lane]) {
        pthread_join(threads[lane], nullptr);
      }
    }
    const uint64_t total_ns = now_ns() - started_ns;
    const uint64_t cpu_ns = cpu_now_ns() - cpu_started_ns;
    failed_lane = failed.load(std::memory_order_relaxed);
    if (!pool_ok || failed_lane != 0) {
      break;
    }
    // The fastest repetition is the representative one: descheduling and
    // host load only ever add time to a run.
    if (repetition == 0 || total_ns < best_ns) {
      best_ns = total_ns;
      // Keep the fastest repetition's per-query latencies too, so the table
      // and `search.total_ms` describe one run rather than two.
      std::memcpy(best_latency_ns.get(), latency_ns.get(),
                  static_cast<size_t>(nq) * sizeof(uint64_t));
    }
    cpu_total_ns += cpu_ns;
  }

  const bool ok = pool_ok && failed_lane == 0;
  if (!pool_ok) {
    set_error(err, err_cap, "cannot create the %u-thread worker pool", workers);
  } else if (failed_lane != 0) {
    set_error(err, err_cap, "%s", args[failed_lane - 1].err);
  }
  if (!ok) {
    std::free(args);
    return false;
  }

  // Fold the per-query results in query order, so the report is independent of
  // how the queries were partitioned.
  out->nprobe = config.nprobe;
  out->effective_nprobe = probes;
  out->k = config.k;
  out->threads = config.threads;
  out->repeat = config.repeat;
  out->kernel = config.kernel;
  out->queries = nq;
  out->ntotal = source.ntotal();
  out->hits_checksum = kFnvBasis;
  out->retained_checksum = kFnvBasis;
  out->recall = RecallStats{};
  for (uint64_t q = 0; q < nq; ++q) {
    out->scanned_vectors += scanned.get()[q];
    out->hits_checksum = (out->hits_checksum ^ hits.get()[q]) * kFnvPrime;
    out->retained_checksum = (out->retained_checksum ^ retained.get()[q]) * kFnvPrime;
    accumulate_recall(&out->recall, hits.get()[q], config.k);
  }
  std::sort(best_latency_ns.get(), best_latency_ns.get() + nq);
  out->latency = latency_stats(best_latency_ns.get(), nq, best_ns);
  out->cpu_ms = static_cast<double>(cpu_total_ns) / 1e6;
  const uint64_t cpu_queries = static_cast<uint64_t>(nq) * config.repeat;
  out->cpu_qps =
      out->cpu_ms > 0.0 ? static_cast<double>(cpu_queries) / (out->cpu_ms / 1000.0) : 0.0;
  out->cpu_us_per_query = cpu_queries != 0
                              ? static_cast<double>(cpu_total_ns) / 1000.0 /
                                    static_cast<double>(cpu_queries)
                              : 0.0;
  out->cpu_measured = cpu_total_ns != 0 ? 1 : 0;
  std::free(args);
  return true;
}

void print_scan_keys(const ScanResult& result) noexcept {
  std::printf("search.kernel=%s\n", kernel_name(result.kernel));
  std::printf("search.threads=%u\n", result.threads);
  std::printf("search.repeat=%u\n", result.repeat);
  std::printf("search.nprobe=%u\n", result.nprobe);
  std::printf("search.effective_nprobe=%u\n", result.effective_nprobe);
  std::printf("search.k=%u\n", result.k);
  std::printf("search.queries=%llu\n", static_cast<unsigned long long>(result.queries));
  std::printf("search.scanned_vectors=%llu\n",
              static_cast<unsigned long long>(result.scanned_vectors));
  // A full sweep is exactly 1.0: no epsilon guard in the denominator.
  const uint64_t scanned_total = result.queries * result.ntotal;
  std::printf("search.scanned_fraction=%.6f\n",
              scanned_total == 0 ? 0.0
                                 : static_cast<double>(result.scanned_vectors) /
                                       static_cast<double>(scanned_total));
  std::printf("search.total_ms=%.3f\n", result.latency.total_ms);
  std::printf("search.mean_ms=%.4f\n", result.latency.mean_ms);
  std::printf("search.p50_ms=%.4f\n", result.latency.p50_ms);
  std::printf("search.p99_ms=%.4f\n", result.latency.p99_ms);
  std::printf("search.qps=%.1f\n", result.latency.qps);
  std::printf("search.cpu_ms=%.3f\n", result.cpu_ms);
  std::printf("search.cpu_qps=%.1f\n", result.cpu_qps);
  std::printf("search.cpu_us_per_query=%.3f\n", result.cpu_us_per_query);
  std::printf("search.cpu_measured=%u\n", result.cpu_measured);
  std::printf("search.mean_recall=%.6f\n", mean_recall(result.recall));
  std::printf("search.min_recall=%.6f\n", result.recall.min);
  std::printf("search.perfect_queries=%llu\n",
              static_cast<unsigned long long>(result.recall.perfect));
  std::printf("search.hits_checksum=%llu\n",
              static_cast<unsigned long long>(result.hits_checksum));
  std::printf("search.retained_checksum=%llu\n",
              static_cast<unsigned long long>(result.retained_checksum));
}

}  // namespace ivfpq
