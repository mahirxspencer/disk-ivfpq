// Trainer: a validated FP32 corpus -> train bundle (`train.ivfpq`, kind 0).
//
// Decides the RAM budget from the corpus header before reading the payload,
// trains through src/train.cpp (SplitMix64 seeding, sequential FP32
// assignments and codes, k-means++ and one PQ codebook per subspace, written
// from the final assignment/mean pass), writes the bundle every later phase
// loads, then validates it back through the shared loader (`baseline_scan
// --train` runs the same check) and reports the tables' shapes.
#include <cstdio>
#include <cstring>

#include "ivfpq/cli.h"
#include "ivfpq/clock.h"
#include "ivfpq/container.h"
#include "ivfpq/dataset.h"
#include "ivfpq/format.h"
#include "ivfpq/io.h"
#include "ivfpq/mem.h"
#include "ivfpq/rss.h"
#include "ivfpq/train.h"

namespace {

using namespace ivfpq;

constexpr size_t kErrorCap = 512;
// Loader, k-means workspace bookkeeping and stdio buffers, on top of the
// payload and the trainer's own working set (see `training_bytes`).
constexpr double kLoaderOverheadMb = 16.0;

double kb_to_mb(uint64_t kb) {
  return static_cast<double>(kb) / 1024.0;
}

void print_error(const char* err) {
  std::fprintf(stderr, "error: %s\n", err);
}

// The params text: the same vocabulary the generator writes, sorted by key, so
// a bundle's blob reads the same whichever trainer produced it.
int format_params(char* buffer, size_t cap, const TrainConfig& config, uint64_t ntotal,
                  uint32_t dim, bool normalized) noexcept {
  return std::snprintf(
      buffer, cap,
      "{\"code_bytes_per_vector\": %u, \"codes_layout\": \"row_major_ntotal_x_m\", "
      "\"dim\": %u, \"dsub\": %u, \"kpq\": %u, \"m\": %u, \"metric\": \"l2_squared\", "
      "\"nlist\": %u, \"normalized\": %s, \"ntotal\": %llu, "
      "\"trainer\": \"tools/index_train\"}",
      config.m, dim, dim / config.m, config.kpq, config.m, config.nlist,
      normalized ? "true" : "false", static_cast<unsigned long long>(ntotal));
}

// The five sections as the bundle stores them. Every payload size is the
// shape's product, which is exactly what `write_container` re-checks.
bool write_train_bundle(const char* path, const TrainConfig& config, const TrainResult& trained,
                        const char* params, uint32_t params_bytes, char* err,
                        size_t err_cap) noexcept {
  const uint64_t m = trained.m;
  const uint64_t kpq = trained.kpq;
  const uint64_t dsub = trained.dsub;
  const uint64_t dim = trained.dim;
  const uint64_t ntotal = trained.ntotal;
  SectionInput sections[5];
  sections[0] = {kSecParams, SectionKind::kText, 0, 0, params, params_bytes};
  sections[1] = {kSecCentroids, SectionKind::kFp32Matrix, config.nlist, dim,
                 trained.centroids.get(),
                 static_cast<uint64_t>(config.nlist) * dim * sizeof(float)};
  sections[2] = {kSecCodebook, SectionKind::kFp32Matrix, m * kpq, dsub,
                 trained.codebook.get(), m * kpq * dsub * sizeof(float)};
  sections[3] = {kSecAssignments, SectionKind::kU32Vector, ntotal, 1,
                 trained.assignments.get(), ntotal * sizeof(uint32_t)};
  sections[4] = {kSecCodes, SectionKind::kU8Matrix, ntotal, m, trained.codes.get(),
                 ntotal * m};
  return write_container(path, ContainerKind::kTrainBundle, sections, 5, err, err_cap);
}

}  // namespace

int main(int argc, char** argv) {
  using namespace ivfpq;

  TrainArgs args{};
  char err[kErrorCap] = {};
  if (parse_train_args(argc, argv, &args, err, sizeof(err)) == ParseStatus::kError) {
    std::fprintf(stderr, "error: %s\n", err);
    print_train_usage(argv[0]);
    return 2;
  }
  if (args.help) {
    print_train_usage(argv[0]);
    return 0;
  }

  std::printf("tool=index_train\n");
  std::fflush(stdout);
  const uint64_t started_ns = now_ns();

  // 1. Header only: the budget is decided before any corpus payload exists.
  VectorSetHeader header{};
  if (!read_vector_set_header(args.vectors_path, &header, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  // Shape checks the header alone can answer, so a bad --nlist/--m/--kpq is a
  // flag error rather than a failure deep inside the trainer.
  if (args.nlist > header.ntotal) {
    std::fprintf(stderr, "error: --nlist %u exceeds the corpus size %llu\n", args.nlist,
                 static_cast<unsigned long long>(header.ntotal));
    return 2;
  }
  if (header.dim % args.m != 0) {
    std::fprintf(stderr, "error: --m %u does not divide the corpus dim %u\n", args.m,
                 header.dim);
    return 2;
  }
  if (args.kpq > header.ntotal) {
    std::fprintf(stderr, "error: --kpq %u exceeds the corpus size %llu\n", args.kpq,
                 static_cast<unsigned long long>(header.ntotal));
    return 2;
  }

  const double payload_mb = bytes_to_mb(header.payload_bytes);
  const double workspace_mb = bytes_to_mb(training_bytes(header.ntotal, header.dim,
                                                         args.nlist, args.m, args.kpq));
  const double planned_mb = payload_mb + workspace_mb + kLoaderOverheadMb;
  std::printf("budget.mb=%llu\n", static_cast<unsigned long long>(args.ram_budget_mb));
  std::printf("budget.payload_mb=%.2f\n", payload_mb);
  std::printf("budget.workspace_mb=%.2f\n", workspace_mb);
  std::printf("budget.planned_working_set_mb=%.2f\n", planned_mb);
  std::printf("budget.fits=%d\n",
              planned_mb <= static_cast<double>(args.ram_budget_mb) ? 1 : 0);
  std::fflush(stdout);
  if (planned_mb > static_cast<double>(args.ram_budget_mb)) {
    std::fprintf(stderr,
                 "error: training needs %.1f MB (%.1f MB corpus + %.1f MB workspace + "
                 "%.0f MB loader) but --ram-budget-mb is %llu; index_train holds the "
                 "whole corpus\n",
                 planned_mb, payload_mb, workspace_mb, kLoaderOverheadMb,
                 static_cast<unsigned long long>(args.ram_budget_mb));
    return 2;
  }

  // 2. Payload, now that the budget has been accepted.
  VectorSet vectors;
  const uint64_t load_started_ns = now_ns();
  if (!load_vector_set(args.vectors_path, &vectors, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  const uint64_t load_ns = now_ns() - load_started_ns;
  if (vectors.ntotal != header.ntotal || vectors.dim != header.dim) {
    std::fprintf(stderr, "error: dataset changed between header read and load\n");
    return 2;
  }
  std::printf("dataset.path=%s\n", args.vectors_path);
  std::printf("dataset.ntotal=%llu\n", static_cast<unsigned long long>(vectors.ntotal));
  std::printf("dataset.dim=%u\n", vectors.dim);
  std::printf("dataset.payload_bytes=%llu\n",
              static_cast<unsigned long long>(vectors.payload_bytes));
  std::printf("dataset.load_ms=%.3f\n", static_cast<double>(load_ns) / 1e6);

  // 3. Train.
  TrainConfig config;
  config.nlist = args.nlist;
  config.m = args.m;
  config.kpq = args.kpq;
  config.iterations = args.iterations;
  config.pq_iterations = args.pq_iterations;
  config.seed = args.seed;
  TrainResult trained;
  const uint64_t train_started_ns = now_ns();
  if (!train_tables(vectors, config, &trained, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  const uint64_t train_ns = now_ns() - train_started_ns;

  // 4. Write the bundle every later phase loads.
  char params[512];
  const int params_bytes =
      format_params(params, sizeof(params), config, vectors.ntotal, vectors.dim,
                    (vectors.flags & kVectorSetFlagNormalized) != 0);
  if (params_bytes <= 0 || static_cast<size_t>(params_bytes) >= sizeof(params)) {
    print_error("cannot format the bundle's params text");
    return 2;
  }
  const uint64_t write_started_ns = now_ns();
  if (!write_train_bundle(args.out_path, config, trained, params,
                          static_cast<uint32_t>(params_bytes), err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  FileReader written;
  if (!written.open(args.out_path, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  const uint64_t write_ns = now_ns() - write_started_ns;

  // 5. Read it back through the shared loader (the check every later phase
  //    runs), so a bundle reported as written is one the phases accept.
  const uint64_t validate_started_ns = now_ns();
  ContainerView view;
  if (!load_container_header(args.out_path, &view, err, sizeof(err)) ||
      !validate_train_bundle(args.out_path, view, vectors, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  const uint64_t validate_ns = now_ns() - validate_started_ns;
  const SectionDesc* centroids = view.find(kSecCentroids);
  const SectionDesc* codebook = view.find(kSecCodebook);

  const RssSnapshot rss = read_rss();
  const uint64_t peak_rss_kb = rss.have_peak ? rss.peak_kb : rss.current_kb;

  std::printf("train.path=%s\n", args.out_path);
  std::printf("train.file_bytes=%llu\n", static_cast<unsigned long long>(written.size()));
  std::printf("train.ntotal=%llu\n", static_cast<unsigned long long>(trained.ntotal));
  std::printf("train.dim=%u\n", trained.dim);
  std::printf("train.nlist=%u\n", trained.nlist);
  std::printf("train.m=%u\n", trained.m);
  std::printf("train.kpq=%u\n", trained.kpq);
  std::printf("train.dsub=%u\n", trained.dsub);
  std::printf("train.centroids_bytes=%llu\n",
              static_cast<unsigned long long>(centroids->bytes));
  std::printf("train.codebook_bytes=%llu\n",
              static_cast<unsigned long long>(codebook->bytes));
  std::printf("train.ivf_passes=%llu\n",
              static_cast<unsigned long long>(trained.ivf_passes));
  std::printf("train.pq_passes=%llu\n",
              static_cast<unsigned long long>(trained.pq_passes));
  std::printf("train.ivf_objective=%.9g\n", trained.ivf_objective);
  std::printf("train.pq_objective=%.9g\n", trained.pq_objective);
  std::printf("train.train_ms=%.3f\n", static_cast<double>(train_ns) / 1e6);
  std::printf("train.write_ms=%.3f\n", static_cast<double>(write_ns) / 1e6);
  std::printf("train.validate_ms=%.3f\n", static_cast<double>(validate_ns) / 1e6);
  std::printf("train.total_ms=%.3f\n", static_cast<double>(now_ns() - started_ns) / 1e6);
  std::printf("peak_rss_kb=%llu\n", static_cast<unsigned long long>(peak_rss_kb));
  std::printf("peak_rss_mb=%.2f\n", kb_to_mb(peak_rss_kb));
  std::printf("current_rss_mb=%.2f\n", kb_to_mb(rss.current_kb));
  std::printf("rss.peak_source=%s\n", rss.have_peak ? "hwm" : "sampled");
  std::printf("rss.source=%s\n", rss.from_proc ? "proc_status" : "getrusage");
  return 0;
}
