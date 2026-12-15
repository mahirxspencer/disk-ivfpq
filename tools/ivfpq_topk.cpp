// Diagnostic: the rows one IVF-PQ query returns, with both distances.
//
// `ivfpq_search` scores a query set and prints one line of aggregates; this
// tool stops at the rows. For each query it runs the engine's ADC search (the
// same centroids, LUT, posting lists, top-k and tie-break), then computes the
// exact FP32 squared L2 from `--vectors` for every retained id and prints:
//
//   query  rank  id  adc_dist  exact_dist
//
// The pair is what makes an approximate rank explainable: `adc_dist` is the
// distance the index ordered the row by, `exact_dist` is the distance the true
// vector has. A large gap, or a row whose exact distance is worse than a later
// row's, is visible here and invisible in a recall average.
//
// The workspace goes through the engine's own `prepare_search`, so the LUT and
// centroid buffers are sized by the same code the benchmark uses; that
// function now takes the depth from the workspace's top-k capacity, and this
// tool allocates 100. The arithmetic is the engine's. `scripts/topk_check.sh`
// pins the first 64 ids to `ivfpq_search`'s own `search.retained_checksum` at
// k=64, so a deeper top-k cannot silently rank differently from the production
// path.
#include <cstdio>
#include <cstring>

#include "ivfpq/clock.h"
#include "ivfpq/dataset.h"
#include "ivfpq/format.h"
#include "ivfpq/index.h"
#include "ivfpq/io.h"
#include "ivfpq/kernel.h"
#include "ivfpq/mem.h"
#include "ivfpq/search.h"

namespace {

using namespace ivfpq;

constexpr size_t kErrorCap = 512;
// This tool's maximum output depth. Deliberately separate from kMaxTopK: that
// constant caps the benchmark's CLI, while here the depth is the top-k capacity
// this tool allocates. The contract is up to 100 rows per query: a query whose
// probed posting lists hold fewer vectors prints fewer, and the header keys
// report that.
constexpr uint32_t kTopkMaxK = 100;

struct Args {
  const char* index_path = nullptr;
  const char* queries_path = nullptr;
  const char* vectors_path = nullptr;
  uint32_t k = 100;
  uint32_t nprobe = 8;
  uint32_t limit_queries = 0;  // 0 = every query
  Kernel kernel = Kernel::kAvx2;
  bool help = false;
};

void print_usage(const char* program) {
  std::printf(
      "usage: %s --index <index.ivfpq> --queries <queries.vset> --vectors <vectors.vset>\n"
      "          [--k 100] [--nprobe 8] [--kernel avx2|scalar] [--limit-queries N]\n"
      "\n"
      "Prints one row per retained vector:\n"
      "  query  rank  id  adc_dist  exact_dist\n"
      "\n"
      "`adc_dist` is the asymmetric squared L2 the index ranked the row by;\n"
      "`exact_dist` is the FP32 squared L2 from the corpus vector, accumulated\n"
      "sequentially over the dimension exactly like the exact scan.\n"
      "The key block before the table describes the run; the table is TSV.\n"
      "\n"
      "  --k             cap on rows per query, 1..%u (default 100); a query\n"
      "                  with fewer probed vectors prints fewer rows\n"
      "  --nprobe        clusters to scan, >= 1 (default 8; clamped to nlist)\n"
      "  --kernel        avx2 (default) or scalar; both give identical distances\n"
      "  --limit-queries print only the first N queries (0 = all)\n",
      program, kTopkMaxK);
}

bool parse_u32(const char* text, uint32_t* out) noexcept {
  if (text == nullptr || text[0] == '\0' || text[0] == '-') {
    return false;
  }
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (end == text || *end != '\0' || value == 0 || value > 0xFFFFFFFFull) {
    return false;
  }
  *out = static_cast<uint32_t>(value);
  return true;
}

bool parse_args(int argc, char** argv, Args* out, char* err, size_t err_cap) noexcept {
  *out = Args{};
  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    const char* value = nullptr;
    const auto take_value = [&]() noexcept -> bool {
      if (i + 1 >= argc) {
        set_error(err, err_cap, "%s requires a value", arg);
        return false;
      }
      value = argv[++i];
      return true;
    };

    if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
      out->help = true;
      return true;
    }
    if (std::strcmp(arg, "--index") == 0) {
      if (!take_value()) {
        return false;
      }
      out->index_path = value;
      continue;
    }
    if (std::strcmp(arg, "--queries") == 0) {
      if (!take_value()) {
        return false;
      }
      out->queries_path = value;
      continue;
    }
    if (std::strcmp(arg, "--vectors") == 0) {
      if (!take_value()) {
        return false;
      }
      out->vectors_path = value;
      continue;
    }
    if (std::strcmp(arg, "--k") == 0) {
      if (!take_value() || !parse_u32(value, &out->k) || out->k > kTopkMaxK) {
        set_error(err, err_cap, "--k must be in 1..%u", kTopkMaxK);
        return false;
      }
      continue;
    }
    if (std::strcmp(arg, "--nprobe") == 0) {
      if (!take_value() || !parse_u32(value, &out->nprobe)) {
        set_error(err, err_cap, "--nprobe must be a positive integer");
        return false;
      }
      continue;
    }
    if (std::strcmp(arg, "--limit-queries") == 0) {
      // 0 is the documented "all queries" value, so it is read as a u64 here
      // rather than through parse_u32, which rejects zero.
      uint64_t parsed = 0;
      if (!take_value()) {
        return false;
      }
      char* end = nullptr;
      parsed = std::strtoull(value, &end, 10);
      if (end == value || *end != '\0' || parsed > 0xFFFFFFFFull) {
        set_error(err, err_cap, "--limit-queries must be an integer >= 0");
        return false;
      }
      out->limit_queries = static_cast<uint32_t>(parsed);
      continue;
    }
    if (std::strcmp(arg, "--kernel") == 0) {
      if (!take_value() || !parse_kernel(value, &out->kernel)) {
        set_error(err, err_cap, "--kernel must be 'avx2' or 'scalar'");
        return false;
      }
      continue;
    }
    set_error(err, err_cap, "unknown flag '%s'", arg);
    return false;
  }

  if (out->index_path == nullptr || out->queries_path == nullptr ||
      out->vectors_path == nullptr) {
    set_error(err, err_cap, "--index, --queries and --vectors are required");
    return false;
  }
  return true;
}

// One row of the table. 20 bytes each, so 20k rows (200 queries x 100) cost
// 400000 B (391 KiB) while the header keys are collected, which is why the
// tool can print every key before the table instead of mixing keys and rows.
struct Row {
  uint32_t query;
  uint32_t rank;
  uint32_t id;
  float adc;
  float exact;
};

// The exact scan's arithmetic, one accumulator over the dimension in FP32.
float exact_distance(const float* vector, const float* query, uint32_t dim) noexcept {
  float acc = 0.0f;
  for (uint32_t d = 0; d < dim; ++d) {
    const float diff = vector[d] - query[d];
    acc += diff * diff;
  }
  return acc;
}

void print_error(const char* err) {
  std::fprintf(stderr, "error: %s\n", err);
}

}  // namespace

int main(int argc, char** argv) {
  using namespace ivfpq;

  Args args{};
  char err[kErrorCap] = {};
  if (!parse_args(argc, argv, &args, err, sizeof(err))) {
    std::fprintf(stderr, "error: %s\n", err);
    print_usage(argv[0]);
    return 2;
  }
  if (args.help) {
    print_usage(argv[0]);
    return 0;
  }

  // 1. The packed index, fully validated. The corpus must be the one the index
  //    was built from: the exact distance of an id is only meaningful then.
  PackedIndex index;
  if (!load_packed_index(args.index_path, &index, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  VectorSet vectors;
  if (!load_vector_set(args.vectors_path, &vectors, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  VectorSet queries;
  if (!load_vector_set(args.queries_path, &queries, err, sizeof(err))) {
    print_error(err);
    return 2;
  }

  std::printf("tool=ivfpq_topk\n");
  std::printf("index.path=%s\n", args.index_path);
  std::printf("index.ntotal=%llu\n", static_cast<unsigned long long>(index.ntotal));
  std::printf("index.dim=%u\n", index.dim);
  std::printf("index.nlist=%u\n", index.nlist);
  std::printf("index.m=%u\n", index.m);
  std::printf("index.kpq=%u\n", index.kpq);
  std::printf("vectors.path=%s\n", args.vectors_path);
  std::printf("vectors.ntotal=%llu\n", static_cast<unsigned long long>(vectors.ntotal));
  std::printf("queries.path=%s\n", args.queries_path);
  std::printf("queries.ntotal=%llu\n", static_cast<unsigned long long>(queries.ntotal));
  std::printf("topk.k=%u\n", args.k);
  std::printf("topk.nprobe=%u\n", args.nprobe);
  std::printf("topk.kernel=%s\n", kernel_name(args.kernel));
  std::fflush(stdout);

  if (vectors.dim != index.dim || queries.dim != index.dim) {
    std::fprintf(stderr, "error: index dim %u, vectors dim %u, queries dim %u\n", index.dim,
                 vectors.dim, queries.dim);
    return 2;
  }
  if (vectors.ntotal != index.ntotal) {
    std::fprintf(stderr,
                 "error: the corpus has %llu vectors but the index holds %llu; the exact "
                 "distance needs the indexed vectors\n",
                 static_cast<unsigned long long>(vectors.ntotal),
                 static_cast<unsigned long long>(index.ntotal));
    return 2;
  }
  if (args.k > index.ntotal) {
    std::fprintf(stderr, "error: --k %u exceeds the %llu indexed vectors\n", args.k,
                 static_cast<unsigned long long>(index.ntotal));
    return 2;
  }

  const uint64_t used_queries =
      args.limit_queries == 0 || args.limit_queries > queries.ntotal
          ? queries.ntotal
          : static_cast<uint64_t>(args.limit_queries);
  const uint32_t probes = args.nprobe < index.nlist ? args.nprobe : index.nlist;
  std::printf("topk.effective_nprobe=%u\n", probes);
  std::printf("topk.queries=%llu\n", static_cast<unsigned long long>(used_queries));

  // 2. The engine's per-worker buffers, prepared by the engine so their sizing
  //    has one owner.
  ResidentClusterSource source(index);
  SearchConfig config;
  config.k = args.k;
  config.nprobe = args.nprobe;
  SearchWorkspace workspace(probes, args.k, 0);
  if (!prepare_search(source, config, &workspace, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  const uint64_t capacity = used_queries * args.k;
  AlignedBuf<Row> rows = alloc_aligned<Row>(static_cast<size_t>(capacity));
  if (!rows) {
    std::fprintf(stderr, "error: cannot allocate %llu output rows\n",
                 static_cast<unsigned long long>(capacity));
    return 2;
  }

  // 3. Search every query and resolve each retained id to its exact distance.
  uint64_t row_count = 0;
  uint64_t scanned = 0;
  uint32_t min_rows = args.k;
  uint64_t short_queries = 0;
  const uint64_t started_ns = now_ns();
  for (uint64_t query = 0; query < used_queries; ++query) {
    const float* query_vector = queries.row(query);
    if (!search_query_adc(source, query_vector, config, args.kernel, &workspace, err,
                          sizeof(err))) {
      print_error(err);
      return 2;
    }
    scanned += probed_vectors(source, workspace);
    const uint32_t returned = workspace.topk.size();
    if (returned < min_rows) {
      min_rows = returned;
    }
    if (returned < args.k) {
      ++short_queries;
    }
    for (uint32_t i = 0; i < returned; ++i) {
      const Candidate& candidate = workspace.topk.data()[i];
      Row& row = rows.get()[row_count];
      row.query = static_cast<uint32_t>(query);
      row.rank = i + 1;
      row.id = candidate.id;
      row.adc = candidate.dist2;
      row.exact = exact_distance(vectors.row(candidate.id), query_vector, index.dim);
      ++row_count;
    }
  }
  const uint64_t elapsed_ns = now_ns() - started_ns;

  // 4. Every key before the table, so a reader parses one header and one block.
  std::printf("topk.rows=%llu\n", static_cast<unsigned long long>(row_count));
  std::printf("topk.min_rows_per_query=%u\n", min_rows);
  std::printf("topk.short_queries=%llu\n", static_cast<unsigned long long>(short_queries));
  std::printf("topk.scanned_vectors=%llu\n", static_cast<unsigned long long>(scanned));
  std::printf("topk.total_ms=%.3f\n", static_cast<double>(elapsed_ns) / 1e6);
  std::printf("query\trank\tid\tadc_dist\texact_dist\n");
  for (uint64_t i = 0; i < row_count; ++i) {
    const Row& row = rows.get()[i];
    std::printf("%u\t%u\t%u\t%.6f\t%.6f\n", row.query, row.rank, row.id,
                static_cast<double>(row.adc), static_cast<double>(row.exact));
  }
  return 0;
}
