// Phase 4 three-way benchmark runner.
//
// Runs the exact FP32 baseline, the mmap IVF-PQ backend and the pread+LRU
// IVF-PQ backend as three child processes of this tool, captures each child's
// `key=value` output, and prints one table:
//
//   mode    threads kernel recall    qps    p50_ms p99_ms peak_rss_mb bytes_read bytes_mapped
//   exact   1       exact  1.000000  ...
//   mmap    4       avx2   0.696500  ...
//   pread   4       avx2   0.696500  ...
//
// One process per mode is what makes the peak-RSS column meaningful: VmHWM is
// monotone, so three modes in one address space would report the maximum of
// the three rather than each mode's own peak. Each child measures and prints
// its own `peak_rss_mb`; the two approximate rows must agree on all six
// `search.*` identity keys, or `compare.identity=0` and the tool exits 1.
//
// `kIdentityKeys` below is the single owner of that list: `--identity-keys`
// prints it and both acceptance scripts read it, so the runner and its checks
// cannot drift onto different keys.
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "ivfpq/cli.h"
#include "ivfpq/format.h"
#include "ivfpq/io.h"
#include "ivfpq/kernel.h"
#include "ivfpq/search.h"

namespace {

using namespace ivfpq;

constexpr size_t kErrorCap = 512;

void print_error(const char* err) {
  std::fprintf(stderr, "error: %s\n", err);
}

// Runs `bin` with `argv`, capturing stdout into a malloc'd NUL-terminated
// buffer. The child inherits stderr, so its diagnostics reach the terminal.
bool run_child(const char* bin, char* const argv[], char** output, char* err,
               size_t err_cap) {
  int fds[2];
  if (::pipe(fds) != 0) {
    set_error(err, err_cap, "pipe: %s", std::strerror(errno));
    return false;
  }
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(fds[0]);
    ::close(fds[1]);
    set_error(err, err_cap, "fork: %s", std::strerror(errno));
    return false;
  }
  if (pid == 0) {
    ::close(fds[0]);
    if (::dup2(fds[1], STDOUT_FILENO) < 0) {
      _exit(127);
    }
    ::close(fds[1]);
    ::execv(bin, argv);
    // Cygwin/MSYS2 builds carry a .exe suffix that execv may not infer.
    char with_suffix[4096];
    std::snprintf(with_suffix, sizeof(with_suffix), "%s.exe", bin);
    ::execv(with_suffix, argv);
    std::fprintf(stderr, "error: cannot execute %s: %s\n", bin, std::strerror(errno));
    _exit(127);
  }
  ::close(fds[1]);

  size_t size = 0;
  size_t capacity = 64 * 1024;
  char* buffer = static_cast<char*>(std::malloc(capacity));
  if (buffer == nullptr) {
    ::close(fds[0]);
    int ignored = 0;
    ::waitpid(pid, &ignored, 0);
    set_error(err, err_cap, "cannot allocate the output buffer");
    return false;
  }
  for (;;) {
    if (size + 4096 + 1 > capacity) {
      capacity *= 2;
      char* bigger = static_cast<char*>(std::realloc(buffer, capacity));
      if (bigger == nullptr) {
        ::close(fds[0]);
        int ignored = 0;
        ::waitpid(pid, &ignored, 0);
        std::free(buffer);
        set_error(err, err_cap, "cannot grow the output buffer");
        return false;
      }
      buffer = bigger;
    }
    const ssize_t got = ::read(fds[0], buffer + size, capacity - size - 1);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      ::close(fds[0]);
      int ignored = 0;
      ::waitpid(pid, &ignored, 0);
      std::free(buffer);
      set_error(err, err_cap, "read from %s: %s", bin, std::strerror(errno));
      return false;
    }
    if (got == 0) {
      break;
    }
    size += static_cast<size_t>(got);
  }
  buffer[size] = '\0';
  ::close(fds[0]);

  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      std::free(buffer);
      set_error(err, err_cap, "waitpid for %s: %s", bin, std::strerror(errno));
      return false;
    }
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::free(buffer);
    set_error(err, err_cap, "%s exited with status %d", bin,
              WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return false;
  }
  *output = buffer;
  return true;
}

// The value of `key=` on its own line. Returns a pointer to the value text
// (terminated by the line break), or nullptr.
const char* find_value(const char* text, const char* key) {
  const size_t length = std::strlen(key);
  const char* line = text;
  while (line != nullptr && *line != '\0') {
    const char* end = std::strchr(line, '\n');
    if (std::strncmp(line, key, length) == 0 && line[length] == '=') {
      return line + length + 1;
    }
    line = end == nullptr ? nullptr : end + 1;
  }
  return nullptr;
}

bool copy_token(const char* text, char* out, size_t out_cap, const char* what, char* err,
                size_t err_cap) {
  const char* value = find_value(text, what);
  if (value == nullptr) {
    set_error(err, err_cap, "the child output has no %s", what);
    return false;
  }
  size_t n = 0;
  while (value[n] != '\0' && value[n] != '\n' && n + 1 < out_cap) {
    out[n] = value[n];
    ++n;
  }
  out[n] = '\0';
  return true;
}

double number_value(const char* text, const char* key, double fallback) {
  const char* value = find_value(text, key);
  return value == nullptr ? fallback : std::strtod(value, nullptr);
}

uint64_t u64_value(const char* text, const char* key, uint64_t fallback) {
  const char* value = find_value(text, key);
  return value == nullptr ? fallback
                          : static_cast<uint64_t>(std::strtoull(value, nullptr, 10));
}

// The six keys that must match across the two approximate rows, in order:
// mean/min recall, perfect queries, both checksums and the scanned count.
// This is the only copy of the list; `scripts/phase{3,4}_check.sh` read it
// with `--identity-keys` rather than naming the keys themselves.
const char* const kIdentityKeys[6] = {
    "search.mean_recall",   "search.min_recall",     "search.perfect_queries",
    "search.hits_checksum", "search.retained_checksum", "search.scanned_vectors"};

// One length for every loop and check, derived from the list itself, so a
// sixth key can never leave a stale `6` behind.
constexpr size_t kIdentityKeyCount = sizeof(kIdentityKeys) / sizeof(kIdentityKeys[0]);
static_assert(kIdentityKeyCount == 6, "the identity comparison covers six keys");

struct Row {
  const char* name = "";
  double recall = 0.0;
  double qps = 0.0;
  double p50_ms = 0.0;
  double p99_ms = 0.0;
  double peak_rss_mb = 0.0;
  uint64_t bytes_read = 0;
  uint64_t bytes_mapped = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t evictions = 0;
  uint64_t threads = 0;
  bool budget_fits = false;
  char kernel[16] = {};
  // 32 bytes leaves room: the longest key here is 24 characters.
  char identity[kIdentityKeyCount][32] = {};
};

// A duplicated name would silently compare one key twice and leave another
// unchecked, so the list is checked before any child runs.
bool identity_keys_are_distinct(char* err, size_t err_cap) {
  for (size_t i = 0; i < kIdentityKeyCount; ++i) {
    for (size_t j = i + 1; j < kIdentityKeyCount; ++j) {
      if (std::strcmp(kIdentityKeys[i], kIdentityKeys[j]) == 0) {
        set_error(err, err_cap, "the identity key %s is listed twice", kIdentityKeys[i]);
        return false;
      }
    }
  }
  return true;
}

bool fill_row(Row* row, const char* output, bool exact, const char* bytes_key, char* err,
               size_t err_cap) {
  const bool ok = exact
                      ? copy_token(output, row->kernel, sizeof(row->kernel), "scan.kind", err,
                                   err_cap)
                      : copy_token(output, row->kernel, sizeof(row->kernel), "search.kernel",
                                   err, err_cap);
  if (!ok) {
    return false;
  }
  const char* recall_key = exact ? "scan.mean_recall" : "search.mean_recall";
  const char* qps_key = exact ? "scan.qps" : "search.qps";
  const char* p50_key = exact ? "scan.p50_ms" : "search.p50_ms";
  const char* p99_key = exact ? "scan.p99_ms" : "search.p99_ms";
  const char* threads_key = exact ? "scan.threads" : "search.threads";
  // Every quantity the table prints must be present, so a child that prints
  // only the identity keys (or skips RSS) cannot pass the comparison.
  const char* const required[7] = {recall_key, qps_key,          p50_key, p99_key,
                                  "peak_rss_mb", threads_key, bytes_key};
  for (const char* key : required) {
    if (find_value(output, key) == nullptr) {
      set_error(err, err_cap, "the %s output has no %s", row->name, key);
      return false;
    }
  }
  row->recall = number_value(output, recall_key, 0.0);
  row->qps = number_value(output, qps_key, 0.0);
  row->p50_ms = number_value(output, p50_key, 0.0);
  row->p99_ms = number_value(output, p99_key, 0.0);
  row->peak_rss_mb = number_value(output, "peak_rss_mb", -1.0);
  row->bytes_read = u64_value(output, "io.bytes_read", 0);
  row->bytes_mapped = u64_value(output, "io.bytes_mapped", 0);
  row->threads = u64_value(output, threads_key, 0);
  if (!(row->qps > 0.0) || !(row->p50_ms > 0.0) || !(row->p99_ms > 0.0) ||
      !(row->peak_rss_mb > 0.0) || row->threads == 0) {
    set_error(err, err_cap, "the %s output has no usable qps/p50/p99/peak", row->name);
    return false;
  }
  if (!exact) {
    row->budget_fits = u64_value(output, "budget.fits", 0) != 0;
    row->hits = u64_value(output, "cache.hits", 0);
    row->misses = u64_value(output, "cache.misses", 0);
    row->evictions = u64_value(output, "cache.evictions", 0);
    for (size_t i = 0; i < kIdentityKeyCount; ++i) {
      if (!copy_token(output, row->identity[i], sizeof(row->identity[i]), kIdentityKeys[i], err,
                      err_cap)) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace ivfpq;

  CompareArgs args{};
  char err[kErrorCap] = {};
  if (parse_compare_args(argc, argv, &args, err, sizeof(err)) == ParseStatus::kError) {
    std::fprintf(stderr, "error: %s\n", err);
    print_compare_usage(argv[0]);
    return 2;
  }
  if (args.help) {
    print_compare_usage(argv[0]);
    return 0;
  }
  // The list is checked before either consumer sees it, so `--identity-keys`
  // cannot hand out a duplicated list that both scripts would then trust.
  if (!identity_keys_are_distinct(err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  if (args.list_identity_keys) {
    for (const char* key : kIdentityKeys) {
      std::printf("%s\n", key);
    }
    return 0;
  }

  char k_text[16];
  char nprobe_text[16];
  char budget_text[24];
  char exact_budget_text[24];
  char threads_text[16];
  std::snprintf(k_text, sizeof(k_text), "%u", args.k);
  std::snprintf(nprobe_text, sizeof(nprobe_text), "%u", args.nprobe);
  std::snprintf(budget_text, sizeof(budget_text), "%llu",
                static_cast<unsigned long long>(args.ram_budget_mb));
  std::snprintf(exact_budget_text, sizeof(exact_budget_text), "%llu",
                static_cast<unsigned long long>(args.exact_budget_mb));
  std::snprintf(threads_text, sizeof(threads_text), "%u", args.threads);
  const char* kernel_text = kernel_name(args.kernel);

  char* exact_argv[] = {const_cast<char*>("baseline_scan"),
                        const_cast<char*>("--vectors"), const_cast<char*>(args.vectors_path),
                        const_cast<char*>("--queries"), const_cast<char*>(args.queries_path),
                        const_cast<char*>("--gt"), const_cast<char*>(args.gt_path),
                        const_cast<char*>("--k"), k_text,
                        const_cast<char*>("--ram-budget-mb"), exact_budget_text,
                        nullptr};
  char* mmap_argv[] = {const_cast<char*>("ivfpq_search"),
                       const_cast<char*>("--index"), const_cast<char*>(args.index_path),
                       const_cast<char*>("--queries"), const_cast<char*>(args.queries_path),
                       const_cast<char*>("--gt"), const_cast<char*>(args.gt_path),
                       const_cast<char*>("--k"), k_text,
                       const_cast<char*>("--nprobe"), nprobe_text,
                       const_cast<char*>("--ram-budget-mb"), budget_text,
                       const_cast<char*>("--threads"), threads_text,
                       const_cast<char*>("--kernel"), const_cast<char*>(kernel_text),
                       const_cast<char*>("--backend"), const_cast<char*>("mmap"),
                       nullptr};
  char* pread_argv[] = {const_cast<char*>("ivfpq_search"),
                        const_cast<char*>("--index"), const_cast<char*>(args.index_path),
                        const_cast<char*>("--queries"), const_cast<char*>(args.queries_path),
                        const_cast<char*>("--gt"), const_cast<char*>(args.gt_path),
                        const_cast<char*>("--k"), k_text,
                        const_cast<char*>("--nprobe"), nprobe_text,
                        const_cast<char*>("--ram-budget-mb"), budget_text,
                        const_cast<char*>("--threads"), threads_text,
                        const_cast<char*>("--kernel"), const_cast<char*>(kernel_text),
                        const_cast<char*>("--backend"), const_cast<char*>("pread"),
                        nullptr};

  struct Mode {
    const char* name;
    const char* bin;
    char* const* argv;
  };
  const Mode modes[3] = {{"exact", args.baseline_bin, exact_argv},
                         {"mmap", args.search_bin, mmap_argv},
                         {"pread", args.search_bin, pread_argv}};
  char* outputs[3] = {};
  Row rows[3] = {};
  int status = 0;
  for (uint32_t i = 0; i < 3; ++i) {
    rows[i].name = modes[i].name;
    if (!run_child(modes[i].bin, modes[i].argv, &outputs[i], err, sizeof(err))) {
      print_error(err);
      status = 2;
      break;
    }
    const char* bytes_key[3] = {"io.bytes_read", "io.bytes_mapped", "io.bytes_read"};
    if (!fill_row(&rows[i], outputs[i], i == 0, bytes_key[i], err, sizeof(err))) {
      print_error(err);
      status = 2;
      break;
    }
  }
  if (status == 0) {
    std::printf(
        "mode   threads kernel     recall    qps      p50_ms  p99_ms  peak_rss_mb  bytes_read  "
        "bytes_mapped  hits     misses   evictions\n");
    for (uint32_t i = 0; i < 3; ++i) {
      const Row& row = rows[i];
      std::printf(
          "%-6s %7llu %-10s %.6f  %8.1f  %6.3f  %6.3f  %11.2f  %10llu  %12llu  %8llu %8llu  %9llu\n",
          row.name, static_cast<unsigned long long>(row.threads), row.kernel, row.recall,
          row.qps, row.p50_ms, row.p99_ms, row.peak_rss_mb,
          static_cast<unsigned long long>(row.bytes_read),
          static_cast<unsigned long long>(row.bytes_mapped),
          static_cast<unsigned long long>(row.hits),
          static_cast<unsigned long long>(row.misses),
          static_cast<unsigned long long>(row.evictions));
    }

    bool identity_ok = true;
    for (size_t i = 0; i < kIdentityKeyCount; ++i) {
      if (std::strcmp(rows[1].identity[i], rows[2].identity[i]) != 0) {
        std::fprintf(stderr, "error: %s differs: mmap %s, pread %s\n", kIdentityKeys[i],
                     rows[1].identity[i], rows[2].identity[i]);
        identity_ok = false;
      }
    }
    if (std::fabs(rows[1].recall - rows[2].recall) > 1e-12) {
      std::fprintf(stderr, "error: mmap recall %.6f != pread recall %.6f\n", rows[1].recall,
                   rows[2].recall);
      identity_ok = false;
    }

    bool ok = identity_ok;
    const double budget = static_cast<double>(args.ram_budget_mb);
    const double exact_budget = static_cast<double>(args.exact_budget_mb);
    if (std::fabs(rows[0].recall - 1.0) > 1e-9) {
      std::fprintf(stderr, "error: the exact baseline recall is %.6f, expected 1.000000\n",
                   rows[0].recall);
      ok = false;
    }
    if (rows[0].peak_rss_mb > exact_budget + 1e-6) {
      std::fprintf(stderr, "error: the exact peak %.2f MB exceeds --exact-budget-mb %.0f\n",
                   rows[0].peak_rss_mb, exact_budget);
      ok = false;
    }
    for (uint32_t i = 1; i < 3; ++i) {
      if (!rows[i].budget_fits) {
        std::fprintf(stderr, "error: %s refused its budget\n", rows[i].name);
        ok = false;
      }
      if (rows[i].peak_rss_mb > budget + 1e-6) {
        std::fprintf(stderr, "error: %s peak %.2f MB exceeds --ram-budget-mb %.0f\n",
                     rows[i].name, rows[i].peak_rss_mb, budget);
        ok = false;
      }
      const bool counted = i == 1 ? rows[i].bytes_mapped != 0 : rows[i].bytes_read != 0;
      if (!counted) {
        std::fprintf(stderr, "error: %s reported no %s\n", rows[i].name,
                     i == 1 ? "mapped bytes" : "read bytes");
        ok = false;
      }
    }
    std::printf("compare.identity=%d\n", identity_ok ? 1 : 0);
    std::printf("compare.ok=%d\n", ok ? 1 : 0);
    std::printf("compare.exact_recall=%.6f\n", rows[0].recall);
    std::printf("compare.adc_recall=%.6f\n", rows[2].recall);
    std::printf("compare.exact_qps=%.1f\n", rows[0].qps);
    std::printf("compare.mmap_qps=%.1f\n", rows[1].qps);
    std::printf("compare.pread_qps=%.1f\n", rows[2].qps);
    std::printf("compare.exact_peak_mb=%.2f\n", rows[0].peak_rss_mb);
    std::printf("compare.mmap_peak_mb=%.2f\n", rows[1].peak_rss_mb);
    std::printf("compare.pread_peak_mb=%.2f\n", rows[2].peak_rss_mb);
    std::printf("compare.exact_bytes_read=%llu\n",
                static_cast<unsigned long long>(rows[0].bytes_read));
    std::printf("compare.mmap_bytes_mapped=%llu\n",
                static_cast<unsigned long long>(rows[1].bytes_mapped));
    std::printf("compare.pread_bytes_read=%llu\n",
                static_cast<unsigned long long>(rows[2].bytes_read));
    std::printf("compare.pread_qps_over_exact=%.2f\n",
                rows[0].qps > 0.0 ? rows[2].qps / rows[0].qps : 0.0);
    std::printf("compare.mmap_qps_over_pread=%.2f\n",
                rows[2].qps > 0.0 ? rows[1].qps / rows[2].qps : 0.0);
    if (!ok) {
      status = 1;
    }
  }
  for (uint32_t i = 0; i < 3; ++i) {
    std::free(outputs[i]);
  }
  return status;
}
