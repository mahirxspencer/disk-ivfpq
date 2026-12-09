// Packer: validated train bundle -> cluster-major index (`index.ivfpq`).
//
// The index rearranges the bundle's row-major codes and implicit ids into one
// page-aligned block per IVF cluster (ids ascending inside a block), plus the
// `cluster_index` that addresses both payloads. That is the layout Phases 3-4
// need for `pread`/`mmap` of a single posting list with one extent.
//
// The packer runs in memory: Phase 1/2 data is small enough, and Phase 3 is the
// phase that introduces an out-of-core packer for 1M+ vectors.
#include <cstdio>
#include <cstring>

#include "ivfpq/cli.h"
#include "ivfpq/clock.h"
#include "ivfpq/container.h"
#include "ivfpq/format.h"
#include "ivfpq/io.h"
#include "ivfpq/mem.h"

namespace {

using namespace ivfpq;

constexpr size_t kErrorCap = 512;

void print_error(const char* err) {
  std::fprintf(stderr, "error: %s\n", err);
}

}  // namespace

int main(int argc, char** argv) {
  using namespace ivfpq;

  PackArgs args{};
  char err[kErrorCap] = {};
  if (parse_pack_args(argc, argv, &args, err, sizeof(err)) == ParseStatus::kError) {
    std::fprintf(stderr, "error: %s\n", err);
    print_pack_usage(argv[0]);
    return 2;
  }
  if (args.help) {
    print_pack_usage(argv[0]);
    return 0;
  }

  std::printf("tool=index_pack\n");
  std::fflush(stdout);
  const uint64_t started_ns = now_ns();

  ContainerView view;
  if (!load_container_header(args.train_path, &view, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  TrainBundleInfo info {};
  const uint64_t validate_started_ns = now_ns();
  if (!derive_train_bundle(args.train_path, view, &info, err, sizeof(err))) {
    print_error(err);
    return 2;
  }

  const SectionDesc* params_sec = view.find(kSecParams);
  const SectionDesc* centroids_sec = view.find(kSecCentroids);
  const SectionDesc* codebook_sec = view.find(kSecCodebook);
  const SectionDesc* assignments_sec = view.find(kSecAssignments);
  const SectionDesc* codes_sec = view.find(kSecCodes);
  if (params_sec == nullptr) {
    std::fprintf(stderr, "error: '%s': train bundle has no params section\n", args.train_path);
    return 2;
  }

  FileReader file;
  if (!file.open(args.train_path, err, sizeof(err))) {
    print_error(err);
    return 2;
  }

  const uint64_t nlist = info.nlist;
  const uint64_t ntotal = info.ntotal;
  const uint64_t m = info.m;
  const uint64_t kpq = info.kpq;
  const uint64_t dsub = info.dsub;
  const uint64_t dim = info.dim;

  AlignedBuf<float> centroids = alloc_aligned<float>(nlist * dim);
  AlignedBuf<float> codebook = alloc_aligned<float>(m * kpq * dsub);
  AlignedBuf<uint32_t> assignments = alloc_aligned<uint32_t>(ntotal);
  AlignedBuf<uint8_t> codes = alloc_aligned<uint8_t>(ntotal * m);
  AlignedBuf<char> params_text = alloc_aligned<char>(params_sec->bytes);
  if (!centroids || !codebook || !assignments || !codes || !params_text) {
    print_error("cannot hold the training bundle in memory");
    return 2;
  }
  if (!file.read_at(centroids_sec->offset, centroids.get(), centroids_sec->bytes, err,
                    sizeof(err)) ||
      !file.read_at(codebook_sec->offset, codebook.get(), codebook_sec->bytes, err,
                    sizeof(err)) ||
      !file.read_at(assignments_sec->offset, assignments.get(), assignments_sec->bytes, err,
                    sizeof(err)) ||
      !file.read_at(codes_sec->offset, codes.get(), codes_sec->bytes, err, sizeof(err)) ||
      !file.read_at(params_sec->offset, params_text.get(), params_sec->bytes, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  // The payload was read once; the value checks run in memory from here.
  if (!check_finite_values(args.train_path, kSecCentroids, centroids.get(), nlist * dim, err,
                           sizeof(err)) ||
      !check_finite_values(args.train_path, kSecCodebook, codebook.get(), m * kpq * dsub, err,
                           sizeof(err)) ||
      !validate_train_values(args.train_path, info, assignments.get(), codes.get(), err,
                             sizeof(err))) {
    print_error(err);
    return 2;
  }
  const uint64_t validate_ns = now_ns() - validate_started_ns;

  // Cluster sizes, then the canonical page-aligned blocks. A block must hold
  // `length * max(m, 4)` bytes so that `codes` (m bytes) and `ids` (4 bytes)
  // share one offset in both payloads.
  AlignedBuf<uint32_t> counts = alloc_aligned<uint32_t>(nlist);
  if (!counts) {
    print_error("cannot allocate the cluster counts");
    return 2;
  }
  std::memset(counts.get(), 0, static_cast<size_t>(nlist * sizeof(uint32_t)));
  for (uint64_t i = 0; i < ntotal; ++i) {
    ++counts.get()[assignments.get()[i]];
  }

  AlignedBuf<ClusterEntry> clusters = alloc_aligned<ClusterEntry>(nlist);
  if (!clusters) {
    print_error("cannot allocate the cluster index");
    return 2;
  }
  const uint64_t stride_unit = m > 4 ? m : 4;
  uint64_t offset = 0;
  for (uint64_t c = 0; c < nlist; ++c) {
    clusters.get()[c].offset = offset;
    clusters.get()[c].length = counts.get()[c];
    clusters.get()[c].reserved = 0;
    offset = align_up_page(offset + static_cast<uint64_t>(counts.get()[c]) * stride_unit);
  }
  const ClusterEntry& last = clusters.get()[nlist - 1];
  const uint64_t codes_bytes = last.offset + static_cast<uint64_t>(last.length) * m;
  const uint64_t ids_bytes = last.offset + static_cast<uint64_t>(last.length) * sizeof(uint32_t);

  AlignedBuf<uint8_t> packed_codes = alloc_aligned<uint8_t>(codes_bytes);
  AlignedBuf<uint32_t> packed_ids = alloc_aligned<uint32_t>(ids_bytes / sizeof(uint32_t));
  AlignedBuf<uint32_t> cursor = alloc_aligned<uint32_t>(nlist);
  if (!packed_codes || !packed_ids || !cursor) {
    print_error("cannot allocate the packed payloads");
    return 2;
  }
  std::memset(packed_codes.get(), 0, static_cast<size_t>(codes_bytes));
  std::memset(packed_ids.get(), 0, static_cast<size_t>(ids_bytes));
  std::memset(cursor.get(), 0, static_cast<size_t>(nlist * sizeof(uint32_t)));

  // Iterating ids ascending is what keeps them ascending inside every block.
  for (uint64_t id = 0; id < ntotal; ++id) {
    const uint32_t cluster = assignments.get()[id];
    const uint32_t position = cursor.get()[cluster]++;
    const uint64_t block_offset = clusters.get()[cluster].offset;
    std::memcpy(packed_codes.get() + block_offset + static_cast<uint64_t>(position) * m,
                codes.get() + id * m, static_cast<size_t>(m));
    packed_ids.get()[block_offset / sizeof(uint32_t) + position] = static_cast<uint32_t>(id);
  }

  SectionInput sections[6];
  sections[0] = {kSecParams, SectionKind::kText, 0, 0, params_text.get(), params_sec->bytes};
  sections[1] = {kSecCentroids, SectionKind::kFp32Matrix, nlist, dim, centroids.get(),
                 centroids_sec->bytes};
  sections[2] = {kSecClusterIndex, SectionKind::kClusterIndex, nlist, 1, clusters.get(),
                 nlist * sizeof(ClusterEntry)};
  sections[3] = {kSecCodes, SectionKind::kU8MatrixPadded, ntotal, m, packed_codes.get(),
                 codes_bytes};
  sections[4] = {kSecIds, SectionKind::kU32VectorPadded, ntotal, 1, packed_ids.get(), ids_bytes};
  sections[5] = {kSecCodebook, SectionKind::kFp32Matrix, m * kpq, dsub, codebook.get(),
                 codebook_sec->bytes};
  if (!write_container(args.out_path, ContainerKind::kPackedIndex, sections, 6, err,
                        sizeof(err))) {
    print_error(err);
    return 2;
  }

  FileReader written;
  if (!written.open(args.out_path, err, sizeof(err))) {
    print_error(err);
    return 2;
  }
  const uint64_t total_ns = now_ns() - started_ns;
  const uint64_t fp32_bytes = ntotal * dim * sizeof(float);
  const uint64_t index_bytes = codes_bytes + ids_bytes;

  std::printf("pack.train.path=%s\n", args.train_path);
  std::printf("pack.train.file_bytes=%llu\n",
              static_cast<unsigned long long>(view.header.file_bytes));
  std::printf("pack.index.path=%s\n", args.out_path);
  std::printf("pack.index.file_bytes=%llu\n",
              static_cast<unsigned long long>(written.size()));
  std::printf("pack.ntotal=%llu\n", static_cast<unsigned long long>(ntotal));
  std::printf("pack.nlist=%llu\n", static_cast<unsigned long long>(nlist));
  std::printf("pack.m=%llu\n", static_cast<unsigned long long>(m));
  std::printf("pack.kpq=%llu\n", static_cast<unsigned long long>(kpq));
  std::printf("pack.dsub=%llu\n", static_cast<unsigned long long>(dsub));
  std::printf("pack.codes_bytes=%llu\n", static_cast<unsigned long long>(codes_bytes));
  std::printf("pack.ids_bytes=%llu\n", static_cast<unsigned long long>(ids_bytes));
  std::printf("pack.codes_pad_bytes=%llu\n",
              static_cast<unsigned long long>(codes_bytes - ntotal * m));
  std::printf("pack.ids_pad_bytes=%llu\n",
              static_cast<unsigned long long>(ids_bytes - ntotal * sizeof(uint32_t)));
  std::printf("pack.fp32_bytes=%llu\n", static_cast<unsigned long long>(fp32_bytes));
  std::printf("pack.ratio=%.2f\n",
              static_cast<double>(fp32_bytes) / static_cast<double>(index_bytes));
  std::printf("pack.validate_ms=%.3f\n", static_cast<double>(validate_ns) / 1e6);
  std::printf("pack.total_ms=%.3f\n", static_cast<double>(total_ns) / 1e6);
  return 0;
}
