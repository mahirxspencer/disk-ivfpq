// Phase 1 reference tool: exact FP32 brute-force k-nearest-neighbour scan.
//
// It decides the RAM budget from the file headers before allocating anything,
// loads the whole FP32 vector set (the exact reference cannot stream without
// either a full scan per query or an index), and measures Recall@k against the
// exact ground truth, per-query latency percentiles, and the process
// high-water RSS from /proc/self/status.
#include <algorithm>
#include <cstdio>
#include <cstring>

#include "ivfpq/bench.h"
#include "ivfpq/cli.h"
#include "ivfpq/clock.h"
#include "ivfpq/container.h"
#include "ivfpq/dataset.h"
#include "ivfpq/exact_scan.h"
#include "ivfpq/format.h"
#include "ivfpq/mem.h"
#include "ivfpq/rss.h"
#include "ivfpq/topk.h"

namespace {

using namespace ivfpq;

constexpr size_t kErrorCap = 512;
// Loader, top-k set, latency table and stdio buffers, on top of the payloads.
constexpr double kLoaderOverheadMb = 16.0;

double kb_to_mb(uint64_t kb) {
  return static_cast<double>(kb) / 1024.0;
}

void print_error(const char* err) {
  std::fprintf(stderr, "error: %s\n", err);
}

bool load_dataset(const BaselineArgs& args, VectorSet* vectors) {
  char err[kErrorCap] = {};
  const uint64_t started_ns = now_ns();
  if (!load_vector_set(args.vectors_path, vectors, err, sizeof(err))) {
    print_error(err);
    return false;
  }
  const uint64_t elapsed_ns = now_ns() - started_ns;

  std::printf("dataset.path=%s\n", args.vectors_path);
  std::printf("dataset.header_bytes=64\n");
  std::printf("dataset.ntotal=%llu\n", static_cast<unsigned long long>(vectors->ntotal));
  std::printf("dataset.dim=%u\n", vectors->dim);
  std::printf("dataset.payload_bytes=%llu\n",
              static_cast<unsigned long long>(vectors->payload_bytes));
  std::printf("dataset.flags=%u\n", vectors->flags);
  std::printf("dataset.load_ms=%.3f\n", static_cast<double>(elapsed_ns) / 1e6);
  std::printf("dataset.load_MBps=%.1f\n",
              bytes_to_mb(vectors->payload_bytes) /
                  (static_cast<double>(elapsed_ns) / 1e9 + 1e-9));
  return true;
}

// Queries and their exact ground truth, cross-validated against the corpus by
// the one implementation this tool shares with `ivfpq_search`.
bool load_query_set_tool(const BaselineArgs& args, uint32_t dim, uint64_t ntotal,
                         QuerySet* out) {
  char err[kErrorCap] = {};
  if (!load_query_set(args.queries_path, args.gt_path, dim, ntotal, args.k, out, err,
                      sizeof(err))) {
    print_error(err);
    return false;
  }
  std::printf("queries.path=%s\n", args.queries_path);
  std::printf("queries.ntotal=%llu\n", static_cast<unsigned long long>(out->queries.ntotal));
  std::printf("queries.load_ms=%.3f\n", static_cast<double>(out->queries_ns) / 1e6);
  std::printf("groundtruth.path=%s\n", args.gt_path);
  std::printf("groundtruth.nq=%llu\n", static_cast<unsigned long long>(out->gt.nq));
  std::printf("groundtruth.k=%u\n", out->gt.k);
  std::printf("groundtruth.payload_bytes=%llu\n",
              static_cast<unsigned long long>(out->gt.nq * out->gt.k *
                                              sizeof(GroundTruthRecord)));
  std::printf("groundtruth.load_ms=%.3f\n", static_cast<double>(out->gt_ns) / 1e6);
  return true;
}

bool print_train_bundle(const BaselineArgs& args, const VectorSet& vectors) {
  char err[kErrorCap] = {};
  ContainerView view;
  if (!load_container_header(args.train_path, &view, err, sizeof(err))) {
    print_error(err);
    return false;
  }
  if (!validate_train_bundle(args.train_path, view, vectors, err, sizeof(err))) {
    print_error(err);
    return false;
  }
  const SectionDesc* centroids = view.find(kSecCentroids);
  const SectionDesc* codebook = view.find(kSecCodebook);
  const SectionDesc* codes = view.find(kSecCodes);

  std::printf("train.path=%s\n", args.train_path);
  std::printf("train.kind=%u\n", view.header.kind);
  std::printf("train.file_bytes=%llu\n",
              static_cast<unsigned long long>(view.header.file_bytes));
  std::printf("train.sections=%u\n", view.header.section_count);
  std::printf("train.nlist=%llu\n", static_cast<unsigned long long>(centroids->rows));
  std::printf("train.m=%llu\n", static_cast<unsigned long long>(codes->cols));
  std::printf("train.kpq=%llu\n",
              static_cast<unsigned long long>(codebook->rows / codes->cols));
  std::printf("train.dsub=%llu\n", static_cast<unsigned long long>(codebook->cols));
  for (uint32_t i = 0; i < view.header.section_count; ++i) {
    const SectionDesc& section = view.sections[i];
    std::printf("train.section.%s.kind=%s\n", section.name,
                section_kind_name(static_cast<SectionKind>(section.kind)));
    std::printf("train.section.%s.bytes=%llu\n", section.name,
                static_cast<unsigned long long>(section.bytes));
    std::printf("train.section.%s.rows=%llu\n", section.name,
                static_cast<unsigned long long>(section.rows));
    std::printf("train.section.%s.cols=%llu\n", section.name,
                static_cast<unsigned long long>(section.cols));
  }
  return true;
}

// One exact scan per query, a single top-k set reused across queries, and one
// latency sample per query. No allocation happens in this loop.
bool scan_and_score(const BaselineArgs& args, const VectorSet& vectors,
                    const VectorSet& queries, const GroundTruth& gt,
                    LatencyStats* latency_out, RecallStats* recall_out) {
  const uint64_t nq = queries.ntotal;
  AlignedBuf<uint64_t> latency_ns = alloc_aligned<uint64_t>(static_cast<size_t>(nq));
  if (!latency_ns) {
    std::fprintf(stderr, "error: cannot allocate the latency table\n");
    return false;
  }
  TopK topk(args.k);
  if (topk.k() != args.k) {
    std::fprintf(stderr, "error: cannot allocate a %u-entry top-k set\n", args.k);
    return false;
  }

  RecallStats recall;
  const uint64_t scan_start_ns = now_ns();
  for (uint64_t q = 0; q < nq; ++q) {
    const uint64_t query_start_ns = now_ns();
    exact_scan(vectors.data.get(), vectors.ntotal, vectors.dim, queries.row(q), &topk);
    latency_ns.get()[q] = now_ns() - query_start_ns;

    topk.sort();
    const uint32_t hits = score_query(topk, gt, q, args.k, &recall.max_abs_dist_err,
                                      &recall.max_rel_dist_err);
    accumulate_recall(&recall, hits, args.k);
    topk.reset();
  }
  const uint64_t total_ns = now_ns() - scan_start_ns;

  std::sort(latency_ns.get(), latency_ns.get() + nq);
  *latency_out = latency_stats(latency_ns.get(), nq, total_ns);
  *recall_out = recall;
  return true;
}

void print_scan_stats(const LatencyStats& latency, const RecallStats& recall,
                      const RssSnapshot& rss, uint64_t peak_rss_kb, uint32_t k) {
  std::printf("scan.k=%u\n", k);
  std::printf("scan.queries=%llu\n", static_cast<unsigned long long>(latency.queries));
  std::printf("scan.total_ms=%.3f\n", latency.total_ms);
  std::printf("scan.mean_ms=%.4f\n", latency.mean_ms);
  std::printf("scan.p50_ms=%.4f\n", latency.p50_ms);
  std::printf("scan.p99_ms=%.4f\n", latency.p99_ms);
  std::printf("scan.qps=%.1f\n", latency.qps);
  std::printf("scan.mean_recall=%.6f\n", mean_recall(recall));
  std::printf("scan.min_recall=%.6f\n", recall.min);
  std::printf("scan.perfect_queries=%llu\n", static_cast<unsigned long long>(recall.perfect));
  std::printf("scan.max_abs_dist_err=%.9g\n", recall.max_abs_dist_err);
  std::printf("scan.max_rel_dist_err=%.9g\n", recall.max_rel_dist_err);
  std::printf("peak_rss_kb=%llu\n", static_cast<unsigned long long>(peak_rss_kb));
  std::printf("peak_rss_mb=%.2f\n", kb_to_mb(peak_rss_kb));
  std::printf("current_rss_mb=%.2f\n", kb_to_mb(rss.current_kb));
  std::printf("rss.peak_source=%s\n", rss.have_peak ? "hwm" : "sampled");
  std::printf("rss.source=%s\n", rss.from_proc ? "proc_status" : "getrusage");
}

}  // namespace

int main(int argc, char** argv) {
  using namespace ivfpq;

  BaselineArgs args{};
  char err[kErrorCap] = {};
  if (parse_baseline_args(argc, argv, &args, err, sizeof(err)) == ParseStatus::kError) {
    std::fprintf(stderr, "error: %s\n", err);
    print_baseline_usage(argv[0]);
    return 2;
  }
  if (args.help) {
    print_baseline_usage(argv[0]);
    return 0;
  }

  std::printf("tool=baseline_scan\n");
  std::printf("scan.kind=exact_fp32\n");
  std::printf("scan.threads=1\n");
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  const bool cpu_avx2 = __builtin_cpu_supports("avx2") != 0;
#else
  const bool cpu_avx2 = false;
#endif
  std::printf("cpu.avx2=%d\n", cpu_avx2 ? 1 : 0);
  std::fflush(stdout);
  if (!cpu_avx2) {
    std::fprintf(stderr,
                 "warning: this build was compiled with -mavx2 but the CPU does not report AVX2\n");
  }

  // Peak RSS checkpoints: VmHWM when /proc exposes it, otherwise the largest
  // VmRSS seen at these checkpoints (reported as rss.peak_source=sampled).
  uint64_t sampled_peak_kb = 0;
  const auto sample_rss = [&sampled_peak_kb]() -> RssSnapshot {
    const RssSnapshot snapshot = read_rss();
    if (snapshot.current_kb > sampled_peak_kb) {
      sampled_peak_kb = snapshot.current_kb;
    }
    return snapshot;
  };
  (void)sample_rss();

  // 1. Headers only: the budget is decided before any payload allocation, so a
  //    budget that cannot hold the corpus refuses before the corpus is read.
  VectorSetHeader vector_header {};
  if (!read_vector_set_header(args.vectors_path, &vector_header, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  const bool have_scan = args.queries_path != nullptr;
  VectorSetHeader query_header {};
  GroundTruthHeader gt_header {};
  if (have_scan) {
    if (!read_vector_set_header(args.queries_path, &query_header, err, sizeof(err))) {
      print_error(err);
      return 2;
    }
    if (query_header.dim != vector_header.dim) {
      std::fprintf(stderr, "error: query dim %u != dataset dim %u\n", query_header.dim,
                   vector_header.dim);
      return 2;
    }
    if (!read_ground_truth_header(args.gt_path, &gt_header, err, sizeof(err))) {
      print_error(err);
      return 2;
    }
    if (gt_header.dim != vector_header.dim) {
      std::fprintf(stderr, "error: ground truth dim %u != dataset dim %u\n", gt_header.dim,
                   vector_header.dim);
      return 2;
    }
  }

  const double payload_mb = bytes_to_mb(
      vector_header.payload_bytes +
      (have_scan ? query_header.payload_bytes + gt_header.payload_bytes : 0));
  const double planned_mb = payload_mb + kLoaderOverheadMb;
  std::printf("budget.mb=%llu\n", static_cast<unsigned long long>(args.ram_budget_mb));
  std::printf("budget.fp32_payload_mb=%.2f\n", payload_mb);
  std::printf("budget.planned_working_set_mb=%.2f\n", planned_mb);
  std::printf("budget.fits=%d\n",
              planned_mb <= static_cast<double>(args.ram_budget_mb) ? 1 : 0);
  std::fflush(stdout);
  if (planned_mb > static_cast<double>(args.ram_budget_mb)) {
    std::fprintf(stderr,
                 "error: the Phase 1 FP32 baseline needs %.1f MB (%.1f MB payload + %.0f MB "
                 "overhead) but --ram-budget-mb is %llu; Phase 3's index is what fits this "
                 "budget on large datasets\n",
                 planned_mb, payload_mb, kLoaderOverheadMb,
                 static_cast<unsigned long long>(args.ram_budget_mb));
    return 2;
  }

  // 2. Payloads, now that the budget has been accepted.
  VectorSet vectors;
  if (!load_dataset(args, &vectors)) {
    return 2;
  }
  if (vectors.ntotal != vector_header.ntotal || vectors.dim != vector_header.dim) {
    std::fprintf(stderr, "error: dataset changed between header read and load\n");
    return 2;
  }
  if (args.train_path != nullptr && !print_train_bundle(args, vectors)) {
    return 2;
  }
  if (!have_scan) {
    std::printf("validate.done=1\n");
    return 0;
  }
  QuerySet input;
  if (!load_query_set_tool(args, vectors.dim, vectors.ntotal, &input)) {
    return 2;
  }
  // What the exact path had to read: the corpus, the queries and the truth.
  const uint64_t io_bytes = vectors.payload_bytes + input.queries.payload_bytes +
                            input.gt.nq * input.gt.k * sizeof(GroundTruthRecord);
  std::printf("io.bytes_read=%llu\n", static_cast<unsigned long long>(io_bytes));

  // 3. Scan.
  LatencyStats latency;
  RecallStats recall;
  if (!scan_and_score(args, vectors, input.queries, input.gt, &latency, &recall)) {
    return 2;
  }

  const RssSnapshot rss = sample_rss();
  const uint64_t peak_rss_kb = rss.have_peak ? rss.peak_kb : sampled_peak_kb;
  print_scan_stats(latency, recall, rss, peak_rss_kb, args.k);

  if (mean_recall(recall) < 1.0) {
    std::fprintf(stderr, "error: mean Recall@%u %.6f is not 1.000000\n", args.k,
                 mean_recall(recall));
    return 1;
  }
  return 0;
}
