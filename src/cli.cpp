#include "ivfpq/cli.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ivfpq/format.h"
#include "ivfpq/io.h"
#include "ivfpq/search.h"

namespace ivfpq {
namespace {

bool parse_u64(const char* text, uint64_t* out) noexcept {
  if (text == nullptr || text[0] == '\0' || text[0] == '-') {
    return false;
  }
  char* end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(text, &end, 10);
  // A literal above UINT64_MAX saturates to it; that would read as a value the
  // caller never passed, so it is rejected like any other bad digit string.
  if (end == text || *end != '\0' || errno == ERANGE) {
    return false;
  }
  *out = static_cast<uint64_t>(value);
  return true;
}

// Bounds before the narrowing cast: 4294967306 would wrap to a valid uint32.
bool parse_bounded_u32(const char* text, uint32_t max_value, uint32_t* out) noexcept {
  uint64_t parsed = 0;
  if (!parse_u64(text, &parsed) || parsed == 0 || parsed > max_value) {
    return false;
  }
  *out = static_cast<uint32_t>(parsed);
  return true;
}

// The disk-only half of `kMaxBudgetMb` (see cli.h): the byte form must fit.
bool budget_fits_bytes(uint64_t mb, char* err, size_t err_cap) noexcept {
  if (mb <= kMaxBudgetMb) {
    return true;
  }
  set_error(err, err_cap,
            "--ram-budget-mb needs an unsigned integer of at most %llu MiB (a larger "
            "value would overflow its 64-bit byte form)",
            static_cast<unsigned long long>(kMaxBudgetMb));
  return false;
}

}  // namespace

ParseStatus parse_baseline_args(int argc, char** argv, BaselineArgs* out, char* err,
                                size_t err_cap) noexcept {
  *out = BaselineArgs{};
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
      return ParseStatus::kOk;
    }
    if (std::strcmp(arg, "--vectors") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->vectors_path = value;
      continue;
    }
    if (std::strcmp(arg, "--queries") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->queries_path = value;
      continue;
    }
    if (std::strcmp(arg, "--gt") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->gt_path = value;
      continue;
    }
    if (std::strcmp(arg, "--train") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->train_path = value;
      continue;
    }
    if (std::strcmp(arg, "--k") == 0) {
      if (!take_value() || !parse_bounded_u32(value, kMaxTopK, &out->k)) {
        set_error(err, err_cap, "--k must be in 1..%u", kMaxTopK);
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--ram-budget-mb") == 0) {
      if (!take_value() || !parse_u64(value, &out->ram_budget_mb)) {
        set_error(err, err_cap, "--ram-budget-mb needs an unsigned integer");
        return ParseStatus::kError;
      }
      continue;
    }
    set_error(err, err_cap, "unknown flag '%s'", arg);
    return ParseStatus::kError;
  }

  if (out->vectors_path == nullptr) {
    set_error(err, err_cap, "--vectors is required");
    return ParseStatus::kError;
  }
  if ((out->queries_path == nullptr) != (out->gt_path == nullptr)) {
    set_error(err, err_cap, "--queries and --gt must be given together");
    return ParseStatus::kError;
  }
  if (out->queries_path == nullptr && out->train_path == nullptr) {
    set_error(err, err_cap, "--queries and --gt (or --train alone) are required");
    return ParseStatus::kError;
  }
  if (out->k == 0 || out->k > kMaxTopK) {
    set_error(err, err_cap, "--k must be in 1..%u", kMaxTopK);
    return ParseStatus::kError;
  }
  if (out->ram_budget_mb == 0) {
    set_error(err, err_cap, "--ram-budget-mb must be >= 1");
    return ParseStatus::kError;
  }
  return ParseStatus::kOk;
}

void print_baseline_usage(const char* program) noexcept {
  std::printf(
      "usage: %s --vectors FILE [--queries FILE --gt FILE] [--train FILE] [options]\n"
      "\n"
      "Phase 1 exact FP32 squared-L2 baseline. Checks the RAM budget from the\n"
      "file headers, loads the FP32 vector set and the exact ground truth,\n"
      "scans, and reports Recall@k, latency and peak RSS.\n"
      "\n"
      "  --vectors FILE       FP32 vector set (.vset), required\n"
      "  --queries FILE       query set (.vset)\n"
      "  --gt FILE            exact ground truth (.igt)\n"
      "  --train FILE         training bundle (.ivfpq); validates its table and\n"
      "                       values, and alone validates without a scan\n"
      "  --k N                neighbours per query (default 10, max %u)\n"
      "  --ram-budget-mb N    budget for the FP32 working set (default 256)\n"
      "  --help               print this text\n"
      "\n"
      "Output is `key=value` lines for scripts. With --queries and --gt the tool\n"
      "scans and exits 0 when Recall@k is 1.0, 1 when it is not; --train alone\n"
      "validates and exits 0. Exit 2 on a usage, load or budget error.\n",
      program, kMaxTopK);
}

ParseStatus parse_pack_args(int argc, char** argv, PackArgs* out, char* err,
                            size_t err_cap) noexcept {
  *out = PackArgs{};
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
      return ParseStatus::kOk;
    }
    if (std::strcmp(arg, "--train") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->train_path = value;
      continue;
    }
    if (std::strcmp(arg, "--out") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->out_path = value;
      continue;
    }
    set_error(err, err_cap, "unknown flag '%s'", arg);
    return ParseStatus::kError;
  }
  if (out->train_path == nullptr) {
    set_error(err, err_cap, "--train is required");
    return ParseStatus::kError;
  }
  if (out->out_path == nullptr) {
    set_error(err, err_cap, "--out is required");
    return ParseStatus::kError;
  }
  return ParseStatus::kOk;
}

void print_pack_usage(const char* program) noexcept {
  std::printf(
      "usage: %s --train FILE --out FILE\n"
      "\n"
      "Packs a validated training bundle into the cluster-major index layout:\n"
      "page-aligned blocks per IVF cluster, parallel `codes` and `ids` payloads,\n"
      "and a canonical `cluster_index`. Validates the bundle first and writes\n"
      "nothing on error.\n"
      "\n"
      "  --train FILE   training bundle (.ivfpq, container kind 0), required\n"
      "  --out FILE     packed index (.ivfpq, container kind 1), required\n"
      "  --help         print this text\n"
      "\n"
      "Exit 0 on success, 2 on a usage or validation error.\n",
      program);
}

ParseStatus parse_search_args(int argc, char** argv, SearchArgs* out, char* err,
                              size_t err_cap) noexcept {
  *out = SearchArgs{};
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
      return ParseStatus::kOk;
    }
    if (std::strcmp(arg, "--index") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->index_path = value;
      continue;
    }
    if (std::strcmp(arg, "--queries") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->queries_path = value;
      continue;
    }
    if (std::strcmp(arg, "--gt") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->gt_path = value;
      continue;
    }
    if (std::strcmp(arg, "--k") == 0) {
      if (!take_value() || !parse_bounded_u32(value, kMaxTopK, &out->k)) {
        set_error(err, err_cap, "--k must be in 1..%u", kMaxTopK);
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--nprobe") == 0) {
      if (!take_value() || !parse_bounded_u32(value, 65536, &out->nprobe)) {
        set_error(err, err_cap, "--nprobe must be in 1..65536");
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--ram-budget-mb") == 0) {
      if (!take_value() || !parse_u64(value, &out->ram_budget_mb)) {
        set_error(err, err_cap, "--ram-budget-mb needs an unsigned integer");
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--threads") == 0) {
      if (!take_value() || !parse_bounded_u32(value, kMaxSearchThreads, &out->threads)) {
        set_error(err, err_cap, "--threads must be in 1..%u", kMaxSearchThreads);
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--kernel") == 0) {
      if (!take_value() || !parse_kernel(value, &out->kernel)) {
        set_error(err, err_cap, "--kernel must be auto, scalar or avx2");
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--repeat") == 0) {
      if (!take_value() || !parse_bounded_u32(value, 10000, &out->repeat)) {
        set_error(err, err_cap, "--repeat must be in 1..10000");
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--backend") == 0) {
      if (!take_value() || !parse_backend(value, &out->backend)) {
        set_error(err, err_cap, "--backend must be resident, pread or mmap");
        return ParseStatus::kError;
      }
      continue;
    }
    set_error(err, err_cap, "unknown flag '%s'", arg);
    return ParseStatus::kError;
  }
  if (out->index_path == nullptr || out->queries_path == nullptr ||
      out->gt_path == nullptr) {
    set_error(err, err_cap, "--index, --queries and --gt are required");
    return ParseStatus::kError;
  }
  if (out->ram_budget_mb == 0) {
    set_error(err, err_cap, "--ram-budget-mb must be >= 1");
    return ParseStatus::kError;
  }
  // Only the disk backends form the byte count, so the resident backend keeps
  // accepting a budget its double comparison can hold.
  if (out->backend != Backend::kResident &&
      !budget_fits_bytes(out->ram_budget_mb, err, err_cap)) {
    return ParseStatus::kError;
  }
  return ParseStatus::kOk;
}

void print_search_usage(const char* program) noexcept {
  std::printf(
      "usage: %s --index FILE --queries FILE --gt FILE [options]\n"
      "\n"
      "Phase 2 in-memory IVF-PQ search with asymmetric distance computation.\n"
      "Checks the RAM budget from the headers, loads the packed index, builds\n"
      "the M x kpq LUT per query, scans the nprobe nearest posting lists and\n"
      "reports Recall@k, latency and peak RSS against the exact baseline.\n"
      "\n"
      "  --index FILE         packed index (.ivfpq, container kind 1), required\n"
      "  --queries FILE       query set (.vset), required\n"
      "  --gt FILE            exact ground truth (.igt), required\n"
      "  --k N                neighbours per query (default 10, max %u)\n"
      "  --nprobe N           posting lists per query (default 8, clamped to nlist)\n"
      "  --threads N          query workers, 1..%u (default 1)\n"
      "  --kernel NAME        auto (default, AVX2), scalar or avx2\n"
      "  --repeat N           run the query set N times: search.total_ms is the\n"
      "                       fastest repetition, search.cpu_ms sums all of them\n"
      "                       (default 1; the CPU clock is coarse, so a short run\n"
      "                       can read zero CPU time, and search.cpu_measured=0\n"
      "                       marks a zero that is below the clock's resolution)\n"
      "  --ram-budget-mb N    budget for the index, queries and cache (default 256;\n"
      "                       the disk backends refuse more than 17592186044415 MiB,\n"
      "                       whose 64-bit byte form would wrap)\n"
      "  --backend NAME       resident (default) or out-of-core pread / mmap\n"
      "  --help               print this text\n"
      "\n"
      "The resident backend needs the whole payload in RAM. The pread and mmap\n"
      "backends keep the fixed payload resident and serve posting lists through\n"
      "an LRU cache sized from --ram-budget-mb; the measured resident high-\n"
      "water mark plus a fixed margin (per-worker LUT and stacks included) is\n"
      "what the cache cannot use. Both kernels compute the same FP32 order.\n"
      "\n"
      "Output is `key=value` lines for scripts. Exit 0 on success, 2 on a\n"
      "usage, load or budget error.\n",
      program, kMaxTopK, kMaxSearchThreads);
}

ParseStatus parse_compare_args(int argc, char** argv, CompareArgs* out, char* err,
                               size_t err_cap) noexcept {
  *out = CompareArgs{};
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
      return ParseStatus::kOk;
    }
    if (std::strcmp(arg, "--index") == 0) {
      if (!take_value()) return ParseStatus::kError;
      out->index_path = value;
      continue;
    }
    if (std::strcmp(arg, "--vectors") == 0) {
      if (!take_value()) return ParseStatus::kError;
      out->vectors_path = value;
      continue;
    }
    if (std::strcmp(arg, "--queries") == 0) {
      if (!take_value()) return ParseStatus::kError;
      out->queries_path = value;
      continue;
    }
    if (std::strcmp(arg, "--gt") == 0) {
      if (!take_value()) return ParseStatus::kError;
      out->gt_path = value;
      continue;
    }
    if (std::strcmp(arg, "--identity-keys") == 0) {
      out->list_identity_keys = true;
      return ParseStatus::kOk;
    }
    if (std::strcmp(arg, "--baseline-bin") == 0) {
      if (!take_value()) return ParseStatus::kError;
      out->baseline_bin = value;
      continue;
    }
    if (std::strcmp(arg, "--search-bin") == 0) {
      if (!take_value()) return ParseStatus::kError;
      out->search_bin = value;
      continue;
    }
    if (std::strcmp(arg, "--k") == 0) {
      if (!take_value() || !parse_bounded_u32(value, kMaxTopK, &out->k)) {
        set_error(err, err_cap, "--k must be in 1..%u", kMaxTopK);
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--nprobe") == 0) {
      if (!take_value() || !parse_bounded_u32(value, 65536, &out->nprobe)) {
        set_error(err, err_cap, "--nprobe must be in 1..65536");
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--threads") == 0) {
      if (!take_value() || !parse_bounded_u32(value, kMaxSearchThreads, &out->threads)) {
        set_error(err, err_cap, "--threads must be in 1..%u", kMaxSearchThreads);
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--ram-budget-mb") == 0) {
      if (!take_value() || !parse_u64(value, &out->ram_budget_mb)) {
        set_error(err, err_cap, "--ram-budget-mb needs an unsigned integer");
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--exact-budget-mb") == 0) {
      if (!take_value() || !parse_u64(value, &out->exact_budget_mb)) {
        set_error(err, err_cap, "--exact-budget-mb needs an unsigned integer");
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--kernel") == 0) {
      if (!take_value() || !parse_kernel(value, &out->kernel)) {
        set_error(err, err_cap, "--kernel must be auto, scalar or avx2");
        return ParseStatus::kError;
      }
      continue;
    }
    set_error(err, err_cap, "unknown flag '%s'", arg);
    return ParseStatus::kError;
  }
  if (out->index_path == nullptr || out->vectors_path == nullptr ||
      out->queries_path == nullptr || out->gt_path == nullptr) {
    set_error(err, err_cap, "--index, --vectors, --queries and --gt are required");
    return ParseStatus::kError;
  }
  if (out->ram_budget_mb == 0 || out->exact_budget_mb == 0) {
    set_error(err, err_cap, "the budgets must be >= 1 MiB");
    return ParseStatus::kError;
  }
  // --ram-budget-mb reaches the disk children, which form the byte count;
  // --exact-budget-mb reaches the exact baseline, which compares MB.
  if (!budget_fits_bytes(out->ram_budget_mb, err, err_cap)) {
    return ParseStatus::kError;
  }
  return ParseStatus::kOk;
}

void print_compare_usage(const char* program) noexcept {
  std::printf(
      "usage: %s --index FILE --vectors FILE --queries FILE --gt FILE [options]\n"
      "\n"
      "Phase 4 three-way runner: runs the exact FP32 baseline, the mmap IVF-PQ\n"
      "backend and the pread+LRU IVF-PQ backend in separate child processes and\n"
      "prints one table of Recall@k, QPS, P50/P99 latency, peak RSS and bytes\n"
      "read. Each child measures its own VmHWM, so the peaks are comparable.\n"
      "The two approximate rows must agree on all six search identity keys.\n"
      "\n"
      "  --index FILE         packed index (.ivfpq, container kind 1), required\n"
      "  --vectors FILE       FP32 vector set for the exact baseline, required\n"
      "  --queries FILE       query set (.vset), required\n"
      "  --gt FILE            exact ground truth (.igt), required\n"
      "  --k N                neighbours per query (default 10, max %u)\n"
      "  --nprobe N           posting lists per query (default 8)\n"
      "  --threads N          query workers for the ADC rows, 1..%u (default 1)\n"
      "  --kernel NAME        auto (default, AVX2), scalar or avx2\n"
      "  --ram-budget-mb N    budget for the mmap/pread rows (default 256; the disk\n"
      "                       children refuse more than 17592186044415 MiB)\n"
      "  --exact-budget-mb N  budget for the FP32 exact row (default 256)\n"
      "  --baseline-bin FILE  exact tool (default build/baseline_scan)\n"
      "  --search-bin FILE    index tool (default build/ivfpq_search)\n"
      "  --identity-keys      print the six search identity keys and exit\n"
      "                       (stops at this flag, like --help)\n"
      "  --help               print this text\n"
      "\n"
      "Output is `key=value` lines plus the table; compare.identity=1 means the\n"
      "mmap and pread rows agree on every search identity key. Exit 0 when all\n"
      "comparisons pass, 1 when one fails, 2 on a usage or child-process error.\n",
      program, kMaxTopK, kMaxSearchThreads);
}

ParseStatus parse_train_args(int argc, char** argv, TrainArgs* out, char* err,
                             size_t err_cap) noexcept {
  *out = TrainArgs{};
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
      return ParseStatus::kOk;
    }
    if (std::strcmp(arg, "--vectors") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->vectors_path = value;
      continue;
    }
    if (std::strcmp(arg, "--out") == 0) {
      if (!take_value()) {
        return ParseStatus::kError;
      }
      out->out_path = value;
      continue;
    }
    if (std::strcmp(arg, "--nlist") == 0) {
      if (!take_value() || !parse_bounded_u32(value, kMaxTrainNlist, &out->nlist)) {
        set_error(err, err_cap, "--nlist must be in 1..%u", kMaxTrainNlist);
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--m") == 0) {
      if (!take_value() || !parse_bounded_u32(value, kMaxTrainSubspaces, &out->m)) {
        set_error(err, err_cap, "--m must be in 1..%u", kMaxTrainSubspaces);
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--kpq") == 0) {
      if (!take_value() || !parse_bounded_u32(value, 256, &out->kpq)) {
        set_error(err, err_cap, "--kpq must be in 1..256");
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--iterations") == 0) {
      if (!take_value() ||
          !parse_bounded_u32(value, kMaxTrainIterations, &out->iterations)) {
        set_error(err, err_cap, "--iterations must be in 1..%u", kMaxTrainIterations);
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--pq-iterations") == 0) {
      if (!take_value() ||
          !parse_bounded_u32(value, kMaxTrainIterations, &out->pq_iterations)) {
        set_error(err, err_cap, "--pq-iterations must be in 1..%u", kMaxTrainIterations);
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--seed") == 0) {
      // Any uint64 is a seed, 0 included, so this one accepts what the
      // bounded shapes reject rather than inventing a floor.
      if (!take_value() || !parse_u64(value, &out->seed)) {
        set_error(err, err_cap, "--seed needs an unsigned integer");
        return ParseStatus::kError;
      }
      continue;
    }
    if (std::strcmp(arg, "--ram-budget-mb") == 0) {
      if (!take_value() || !parse_u64(value, &out->ram_budget_mb)) {
        set_error(err, err_cap, "--ram-budget-mb needs an unsigned integer");
        return ParseStatus::kError;
      }
      continue;
    }
    set_error(err, err_cap, "unknown flag '%s'", arg);
    return ParseStatus::kError;
  }
  if (out->vectors_path == nullptr || out->out_path == nullptr) {
    set_error(err, err_cap, "--vectors and --out are required");
    return ParseStatus::kError;
  }
  // The trainer is resident like the exact baseline, so its budget is compared
  // in MB and needs no byte-form bound; only a zero is refused.
  if (out->ram_budget_mb == 0) {
    set_error(err, err_cap, "--ram-budget-mb must be >= 1");
    return ParseStatus::kError;
  }
  return ParseStatus::kOk;
}

void print_train_usage(const char* program) noexcept {
  std::printf(
      "usage: %s --vectors FILE --out FILE [options]\n"
      "\n"
      "Trains an IVF-PQ train bundle from a validated FP32 corpus: k-means++\n"
      "seeding, Lloyd passes with farthest-point reseeding, then the final\n"
      "assignment/mean pass the bundle is built from, one PQ codebook per\n"
      "subspace, then the codes. Each centroid is exactly the float64 mean of\n"
      "the rows its assignment names, and each code the scans' sequential\n"
      "FP32 nearest codebook entry, so the bundle can be re-derived from its\n"
      "own tables; the SplitMix64 seed makes a corpus and a seed always write\n"
      "the same bytes.\n"
      "\n"
      "  --vectors FILE       FP32 corpus (.vset), required\n"
      "  --out FILE           training bundle (.ivfpq, container kind 0), required\n"
      "  --nlist N             IVF clusters (default 256, 1..%u, <= the corpus\n"
      "                        size)\n"
      "  --m N                 PQ subspaces (default 16, must divide the corpus\n"
      "                        dim)\n"
      "  --kpq N               codebook entries per subspace (default 256, 1..256)\n"
      "  --iterations N        IVF Lloyd passes (default 15, max %u)\n"
      "  --pq-iterations N     PQ Lloyd passes per subspace (default 10, max %u)\n"
      "  --seed N              SplitMix64 seed (default 7; any unsigned value)\n"
      "  --ram-budget-mb N    budget for the corpus and the workspace (default\n"
      "                        256; the trainer holds the whole corpus, so a larger\n"
      "                        one is refused before the payload is read)\n"
      "  --help                print this text\n"
      "\n"
      "Output is `key=value` lines, and the written bundle is validated back\n"
      "through the loader every later phase uses. Exit 0 on success, 2 on a\n"
      "usage, load, budget or shape error.\n",
      program, kMaxTrainNlist, kMaxTrainIterations, kMaxTrainIterations);
}

}  // namespace ivfpq
