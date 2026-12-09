// Phase 2/3/4 benchmark: IVF-PQ search with ADC.
//
// For every query it selects the nprobe nearest IVF centroids, builds the
// M x kpq LUT, scans those posting lists and reports Recall@k against the
// exact ground truth plus latency and peak RSS. `--backend resident` is the
// Phase 2 in-memory path; `pread` and `mmap` keep the fixed payload resident
// and serve posting lists through an LRU cache sized from
// `--ram-budget-mb`, so the index may be larger than the budget.
//
// Phase 4 adds `--kernel scalar|avx2` and `--threads N`. Both kernels produce
// identical distances (the acceptance compares the six per-query keys); the
// AVX2 kernel reads transposed copies of the fixed payload and runs eight
// accumulators at once. `--threads N` runs N query workers with private
// workspaces over the one `ClusterSource`; the disk cache pins each worker's
// block until that worker asks for its next one.
//
// The scan and its printed `search.*` keys live in `run_scan` + `print_scan_keys`
// (`ivfpq/scan.h`), shared by this tool and `ivfpq_compare`, so their identity
// is structural rather than a property of two hand-maintained loops.
#include <cstdio>
#include <cstring>
#include <utility>

#include "ivfpq/bench.h"
#include "ivfpq/cli.h"
#include "ivfpq/clock.h"
#include "ivfpq/dataset.h"
#include "ivfpq/disk.h"
#include "ivfpq/format.h"
#include "ivfpq/index.h"
#include "ivfpq/io.h"
#include "ivfpq/mem.h"
#include "ivfpq/rss.h"
#include "ivfpq/scan.h"
#include "ivfpq/search.h"
#include "ivfpq/topk.h"

namespace {

using namespace ivfpq;

constexpr size_t kErrorCap = 512;
// Loader, top-k sets, LUT and stdio buffers on top of payloads for the
// resident backend; the disk backend measures its own fixed load instead.
constexpr double kLoaderOverheadMb = 16.0;
constexpr uint64_t kMebibyte = 1024ull * 1024ull;

double kb_to_mb(uint64_t kb) {
  return static_cast<double>(kb) / 1024.0;
}

void print_error(const char* err) {
  std::fprintf(stderr, "error: %s\n", err);
}

// Queries and their exact ground truth, cross-validated against the index by
// the one implementation that `baseline_scan` shares.
bool load_query_set_tool(const SearchArgs& args, uint32_t dim, uint64_t ntotal,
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
  std::printf("groundtruth.load_ms=%.3f\n", static_cast<double>(out->gt_ns) / 1e6);
  return true;
}

void print_index_structure_keys(const char* path, uint64_t file_bytes,
                                const IndexStructure& structure) {
  const uint64_t fixed_bytes = fixed_payload_bytes(structure);
  std::printf("index.path=%s\n", path);
  std::printf("index.file_bytes=%llu\n", static_cast<unsigned long long>(file_bytes));
  std::printf("index.ntotal=%llu\n", static_cast<unsigned long long>(structure.ntotal));
  std::printf("index.dim=%u\n", structure.dim);
  std::printf("index.nlist=%u\n", structure.nlist);
  std::printf("index.m=%u\n", structure.m);
  std::printf("index.kpq=%u\n", structure.kpq);
  std::printf("index.dsub=%u\n", structure.dsub);
  std::printf("index.codes_bytes=%llu\n",
              static_cast<unsigned long long>(structure.codes_bytes));
  std::printf("index.ids_bytes=%llu\n", static_cast<unsigned long long>(structure.ids_bytes));
  std::printf("index.payload_bytes=%llu\n",
              static_cast<unsigned long long>(structure.payload_bytes));
  std::printf("index.payload_mb=%.2f\n", bytes_to_mb(structure.payload_bytes));
  std::printf("index.fixed_payload_mb=%.2f\n", bytes_to_mb(fixed_bytes));
}

void print_budget_keys(const BudgetPlan& budget) {
  std::printf("budget.mb=%llu\n",
              static_cast<unsigned long long>(budget.budget_bytes / kMebibyte));
  std::printf("budget.fixed_mb=%.2f\n", bytes_to_mb(budget.fixed_bytes));
  std::printf("budget.resident_mb=%.2f\n", bytes_to_mb(budget.resident_bytes));
  std::printf("budget.margin_mb=%.2f\n", bytes_to_mb(budget.margin_bytes));
  std::printf("budget.cache_mb=%.2f\n", bytes_to_mb(budget.cache_bytes));
  std::printf("budget.usable_mb=%.2f\n", bytes_to_mb(budget.usable_bytes));
  std::printf("budget.block_pair_mb=%.2f\n", bytes_to_mb(budget.block_pair_bytes));
  std::printf("budget.slots=%llu\n", static_cast<unsigned long long>(budget.slots));
  std::printf("budget.threads=%u\n", budget.threads);
  std::printf("budget.fits=%d\n", budget.fits ? 1 : 0);
}

void print_rss_keys(const RssSnapshot& rss, uint64_t peak_rss_kb) {
  std::printf("peak_rss_kb=%llu\n", static_cast<unsigned long long>(peak_rss_kb));
  std::printf("peak_rss_mb=%.2f\n", kb_to_mb(peak_rss_kb));
  std::printf("current_rss_mb=%.2f\n", kb_to_mb(rss.current_kb));
  std::printf("rss.peak_source=%s\n", rss.have_peak ? "hwm" : "sampled");
  std::printf("rss.source=%s\n", rss.from_proc ? "proc_status" : "getrusage");
}

// The out-of-core path: structure and queries first, then the fixed payload
// and the measured budget, then the same scan as the resident path.
int run_disk_search(const SearchArgs& args) {
  char err[kErrorCap] = {};
  std::printf("backend=%s\n", backend_name(args.backend));
  std::fflush(stdout);

  // Queries and ground truth must be resident before the budget is measured,
  // so VmHWM inside `open` already accounts for them.
  FileReader structure_file;
  if (!structure_file.open(args.index_path, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  IndexStructure structure;
  if (!inspect_packed_structure(args.index_path, structure_file, &structure, err,
                                sizeof(err))) {
    print_error(err);
    return 2;
  }
  print_index_structure_keys(args.index_path, structure_file.size(), structure);
  // The structure is validated; only the reader's own descriptor is released.
  structure_file.close();

  QuerySet input;
  if (!load_query_set_tool(args, structure.dim, structure.ntotal, &input)) {
    return 2;
  }
  const VectorSet& queries = input.queries;
  const GroundTruth& gt = input.gt;
  std::fflush(stdout);

  DiskIndex index;
  const uint64_t open_started_ns = now_ns();
  if (!index.open(args.index_path, args.backend, args.ram_budget_mb * kMebibyte,
                  args.threads, std::move(structure), err, sizeof(err))) {
    print_budget_keys(index.budget());
    print_error(err);
    return 2;
  }
  const uint64_t open_ns = now_ns() - open_started_ns;
  std::printf("index.open_ms=%.3f\n", static_cast<double>(open_ns) / 1e6);
  print_budget_keys(index.budget());
  const BudgetPlan& budget = index.budget();
  std::printf("cache.capacity_bytes=%llu\n",
              static_cast<unsigned long long>(index.stats().capacity_bytes));
  std::printf("cache.block_pair_bytes=%llu\n",
              static_cast<unsigned long long>(budget.block_pair_bytes));

  const ScanConfig config{args.k,       args.nprobe, args.kernel,
                          args.threads, args.repeat};
  ScanResult scan;
  if (!run_scan(index, queries, gt, config, &scan, err, sizeof(err))) {
    print_error(err);
    return 2;
  }

  const DiskCacheStats& cache = index.stats();
  const RssSnapshot rss = read_rss();
  print_scan_keys(scan);
  std::printf("cache.hits=%llu\n", static_cast<unsigned long long>(cache.hits));
  std::printf("cache.misses=%llu\n", static_cast<unsigned long long>(cache.misses));
  std::printf("cache.evictions=%llu\n", static_cast<unsigned long long>(cache.evictions));
  std::printf("cache.reads=%llu\n", static_cast<unsigned long long>(cache.reads));
  std::printf("cache.bytes_read=%llu\n", static_cast<unsigned long long>(cache.bytes_read));
  std::printf("cache.bytes_mapped=%llu\n",
              static_cast<unsigned long long>(cache.bytes_mapped));
  std::printf("cache.resident_bytes=%llu\n",
              static_cast<unsigned long long>(cache.resident_bytes));
  std::printf("cache.peak_resident_bytes=%llu\n",
              static_cast<unsigned long long>(cache.peak_resident_bytes));
  // Read and mapped volumes are separate keys: pread copies a block pair
  // into a slot, while mmap maps a window whose pages the kernel faults on
  // demand, so a mapped page is not a read syscall. The fixed payload was
  // read at open by both backends and is reported on its own.
  std::printf("io.bytes_read=%llu\n", static_cast<unsigned long long>(
                  args.backend == Backend::kPread ? cache.bytes_read : 0));
  std::printf("io.bytes_mapped=%llu\n", static_cast<unsigned long long>(
                  args.backend == Backend::kMmap ? cache.bytes_mapped : 0));
  std::printf("io.fixed_bytes=%llu\n",
              static_cast<unsigned long long>(budget.fixed_bytes));
  print_rss_keys(rss, rss.peak_kb);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace ivfpq;

  SearchArgs args{};
  char err[kErrorCap] = {};
  if (parse_search_args(argc, argv, &args, err, sizeof(err)) == ParseStatus::kError) {
    std::fprintf(stderr, "error: %s\n", err);
    print_search_usage(argv[0]);
    return 2;
  }
  if (args.help) {
    print_search_usage(argv[0]);
    return 0;
  }

  std::printf("tool=ivfpq_search\n");
  std::printf("search.kind=ivf_pq_adc\n");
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

  if (args.backend != Backend::kResident) {
    return run_disk_search(args);
  }

  uint64_t sampled_peak_kb = 0;
  const auto sample_rss = [&sampled_peak_kb]() -> RssSnapshot {
    const RssSnapshot snapshot = read_rss();
    if (snapshot.current_kb > sampled_peak_kb) {
      sampled_peak_kb = snapshot.current_kb;
    }
    return snapshot;
  };
  (void)sample_rss();

  // 1. Headers only: the budget is decided before any payload is loaded.
  PackedIndex index;
  if (!inspect_packed_index(args.index_path, &index, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  VectorSetHeader query_header {};
  if (!read_vector_set_header(args.queries_path, &query_header, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  if (query_header.dim != index.dim) {
    std::fprintf(stderr, "error: query dim %u != index dim %u\n", query_header.dim, index.dim);
    return 2;
  }
  GroundTruthHeader gt_header {};
  if (!read_ground_truth_header(args.gt_path, &gt_header, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  if (gt_header.dim != index.dim) {
    std::fprintf(stderr, "error: ground truth dim %u != index dim %u\n", gt_header.dim, index.dim);
    return 2;
  }
  if (gt_header.nq != query_header.ntotal) {
    std::fprintf(stderr, "error: ground truth has %llu queries, query set has %llu\n",
                 static_cast<unsigned long long>(gt_header.nq),
                 static_cast<unsigned long long>(query_header.ntotal));
    return 2;
  }

  // The resident loader also derives the AVX2 scan mirrors (a second copy of
  // the fixed matrices, `dim*nlist*4 + dim*kpq*4` bytes); the disk reader
  // counts them in its own fixed payload.
  const uint64_t mirrors_bytes =
      static_cast<uint64_t>(index.nlist) * index.dim * sizeof(float) +
      static_cast<uint64_t>(index.m) * index.kpq * index.dsub * sizeof(float);
  const double payload_mb = bytes_to_mb(index.payload_bytes + query_header.payload_bytes +
                                        gt_header.payload_bytes + mirrors_bytes);
  const double planned_mb = payload_mb + kLoaderOverheadMb;
  std::printf("budget.mb=%llu\n", static_cast<unsigned long long>(args.ram_budget_mb));
  std::printf("budget.index_payload_mb=%.2f\n", bytes_to_mb(index.payload_bytes));
  std::printf("budget.scan_mirrors_mb=%.2f\n", bytes_to_mb(mirrors_bytes));
  std::printf("budget.planned_working_set_mb=%.2f\n", planned_mb);
  std::printf("budget.fits=%d\n",
              planned_mb <= static_cast<double>(args.ram_budget_mb) ? 1 : 0);
  std::fflush(stdout);
  if (planned_mb > static_cast<double>(args.ram_budget_mb)) {
    std::fprintf(stderr,
                 "error: the Phase 2 resident index needs %.1f MB (%.1f MB payload + %.0f MB "
                 "overhead) but --ram-budget-mb is %llu; Phase 3's LRU cache is what fits "
                 "this budget on large datasets\n",
                 planned_mb, payload_mb, kLoaderOverheadMb,
                 static_cast<unsigned long long>(args.ram_budget_mb));
    return 2;
  }

  // 2. Payloads.
  const uint64_t load_started_ns = now_ns();
  if (!load_packed_index(args.index_path, &index, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  const uint64_t load_ns = now_ns() - load_started_ns;
  // The same printer as the disk path: one owner of the `index.*` schema.
  print_index_structure_keys(args.index_path, index.file_bytes, structure_of(index));
  std::printf("index.load_ms=%.3f\n", static_cast<double>(load_ns) / 1e6);
  std::printf("index.load_MBps=%.1f\n",
              bytes_to_mb(index.payload_bytes) / (static_cast<double>(load_ns) / 1e9 + 1e-9));

  QuerySet input;
  if (!load_query_set_tool(args, index.dim, index.ntotal, &input)) {
    return 2;
  }
  const VectorSet& queries = input.queries;
  const GroundTruth& gt = input.gt;

  // 3. Search through the same loop as the disk backends.
  ResidentClusterSource source(index);
  const ScanConfig config{args.k,       args.nprobe, args.kernel,
                          args.threads, args.repeat};
  ScanResult scan;
  if (!run_scan(source, queries, gt, config, &scan, err, sizeof(err))) {
    print_error(err);
    return 2;
  }

  const RssSnapshot rss = sample_rss();
  const uint64_t peak_rss_kb = rss.have_peak ? rss.peak_kb : sampled_peak_kb;
  print_scan_keys(scan);
  std::printf("io.bytes_read=%llu\n",
              static_cast<unsigned long long>(index.payload_bytes));
  std::printf("io.bytes_mapped=0\n");
  std::printf("io.fixed_bytes=0\n");
  print_rss_keys(rss, peak_rss_kb);
  return 0;
}
