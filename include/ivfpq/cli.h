// Strict, allocation-light flag parsers for the tools. Parsing errors are
// reported through a caller-provided buffer; the tools exit with code 2.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ivfpq/backend.h"
#include "ivfpq/kernel.h"
#include "ivfpq/train.h"

namespace ivfpq {

// The largest --ram-budget-mb whose byte form fits a uint64 (MiB * 1 MiB):
// 2^44 - 1 MiB, a byte budget just under 2^64 (2^44 MiB itself wraps to 0).
// The disk paths multiply the flag by 1 MiB, so they refuse a larger value
// instead of reading a budget the caller never passed; the exact baseline and
// the resident backend compare MB in floating point and stay unbounded.
inline constexpr uint64_t kMaxBudgetMb = UINT64_MAX / (1024ull * 1024ull);

struct BaselineArgs {
  const char* vectors_path = nullptr;
  const char* queries_path = nullptr;
  const char* gt_path = nullptr;
  const char* train_path = nullptr;
  uint32_t k = 10;
  uint64_t ram_budget_mb = 256;  // checked against the planned FP32 footprint
  bool help = false;
};

struct PackArgs {
  const char* train_path = nullptr;
  const char* out_path = nullptr;
  bool help = false;
};

struct SearchArgs {
  const char* index_path = nullptr;
  const char* queries_path = nullptr;
  const char* gt_path = nullptr;
  uint32_t k = 10;
  uint32_t nprobe = 8;
  uint32_t threads = 1;
  uint32_t repeat = 1;
  uint64_t ram_budget_mb = 256;
  Backend backend = Backend::kResident;
  Kernel kernel = Kernel::kAvx2;
  bool help = false;
};

struct CompareArgs {
  const char* index_path = nullptr;
  const char* vectors_path = nullptr;
  const char* queries_path = nullptr;
  const char* gt_path = nullptr;
  const char* baseline_bin = "build/baseline_scan";
  const char* search_bin = "build/ivfpq_search";
  uint32_t k = 10;
  uint32_t nprobe = 8;
  uint32_t threads = 1;
  uint64_t ram_budget_mb = 256;
  uint64_t exact_budget_mb = 256;
  Kernel kernel = Kernel::kAvx2;
  bool help = false;
  // Machine helper: print the six search identity keys and exit. The list's
  // single owner is `tools/ivfpq_compare.cpp`; the acceptance scripts read it
  // here instead of spelling the keys out a second time.
  bool list_identity_keys = false;
};

// The trainer: the corpus and the output bundle, the four shapes (nlist, m,
// kpq) with their pass counts, the SplitMix64 seed and the budget. Parse-time
// checks are bounds only; whether nlist/kpq fit the corpus and m divides its
// dim is answered from the corpus header, before any payload is read.
struct TrainArgs {
  const char* vectors_path = nullptr;
  const char* out_path = nullptr;
  uint32_t nlist = 256;
  uint32_t m = 16;
  uint32_t kpq = 256;
  uint32_t iterations = 15;
  uint32_t pq_iterations = 10;
  uint64_t seed = 7;
  uint64_t ram_budget_mb = 256;
  bool help = false;
};

enum class ParseStatus { kOk, kError };

ParseStatus parse_baseline_args(int argc, char** argv, BaselineArgs* out, char* err,
                                size_t err_cap) noexcept;
void print_baseline_usage(const char* program) noexcept;

ParseStatus parse_pack_args(int argc, char** argv, PackArgs* out, char* err,
                            size_t err_cap) noexcept;
void print_pack_usage(const char* program) noexcept;

ParseStatus parse_search_args(int argc, char** argv, SearchArgs* out, char* err,
                              size_t err_cap) noexcept;
void print_search_usage(const char* program) noexcept;

ParseStatus parse_compare_args(int argc, char** argv, CompareArgs* out, char* err,
                               size_t err_cap) noexcept;
void print_compare_usage(const char* program) noexcept;

ParseStatus parse_train_args(int argc, char** argv, TrainArgs* out, char* err,
                             size_t err_cap) noexcept;
void print_train_usage(const char* program) noexcept;

}  // namespace ivfpq
