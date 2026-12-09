#include "ivfpq/index.h"

#include <cmath>
#include <cstring>
#include <utility>

#include "ivfpq/container.h"
#include "ivfpq/io.h"

namespace ivfpq {
namespace {

constexpr uint32_t kMaxKpq = 256;

// Everything a structural validation implies. `clusters` is read (or validated
// from the lengths) but the payload sections are not.
struct IndexLayout {
  uint64_t ntotal = 0;
  uint32_t dim = 0;
  uint32_t m = 0;
  uint32_t kpq = 0;
  uint32_t dsub = 0;
  uint32_t nlist = 0;
  uint64_t codes_bytes = 0;
  uint64_t ids_bytes = 0;
  const SectionDesc* centroids = nullptr;
  const SectionDesc* cluster_index = nullptr;
  const SectionDesc* codes = nullptr;
  const SectionDesc* ids = nullptr;
  const SectionDesc* codebook = nullptr;
  AlignedBuf<ClusterEntry> clusters;
};

// The one consumer of a validated `IndexStructure`, so the tool's inspection,
// the resident load and the disk load cannot disagree about the shape.
void assign_structure(IndexStructure&& structure, uint64_t file_bytes,
                      PackedIndex* out) noexcept {
  out->ntotal = structure.ntotal;
  out->dim = structure.dim;
  out->m = structure.m;
  out->kpq = structure.kpq;
  out->dsub = structure.dsub;
  out->nlist = structure.nlist;
  out->codes_bytes = structure.codes_bytes;
  out->ids_bytes = structure.ids_bytes;
  out->payload_bytes = structure.payload_bytes;
  out->file_bytes = file_bytes;
  out->clusters = std::move(structure.clusters);
}

bool inspect_header(const char* path, ContainerView* view, IndexLayout* layout, char* err,
                    size_t err_cap) noexcept {
  if (!load_container_header(path, view, err, err_cap)) {
    return false;
  }
  if (view->header.kind != static_cast<uint32_t>(ContainerKind::kPackedIndex)) {
    set_error(err, err_cap, "'%s': container kind is %u, not a packed index (kind 1)", path,
              view->header.kind);
    return false;
  }
  layout->centroids = view->find(kSecCentroids);
  layout->cluster_index = view->find(kSecClusterIndex);
  layout->codes = view->find(kSecCodes);
  layout->ids = view->find(kSecIds);
  layout->codebook = view->find(kSecCodebook);
  const SectionDesc* params = view->find(kSecParams);
  if (params == nullptr) {
    set_error(err, err_cap, "'%s': packed index has no params section", path);
    return false;
  }
  if (static_cast<SectionKind>(params->kind) != SectionKind::kText) {
    set_error(err, err_cap, "'%s': section 'params' has kind %s, expected text", path,
              section_kind_name(static_cast<SectionKind>(params->kind)));
    return false;
  }
  if (layout->centroids == nullptr || layout->cluster_index == nullptr ||
      layout->codes == nullptr || layout->ids == nullptr || layout->codebook == nullptr) {
    set_error(err, err_cap,
              "'%s': packed index is missing one of centroids/cluster_index/codes/ids/codebook",
              path);
    return false;
  }
  const auto expect = [&](const SectionDesc& section, SectionKind kind) -> bool {
    if (static_cast<SectionKind>(section.kind) == kind) {
      return true;
    }
    set_error(err, err_cap, "'%s': section '%s' has kind %s, expected %s", path, section.name,
              section_kind_name(static_cast<SectionKind>(section.kind)), section_kind_name(kind));
    return false;
  };
  if (!expect(*layout->centroids, SectionKind::kFp32Matrix) ||
      !expect(*layout->cluster_index, SectionKind::kClusterIndex) ||
      !expect(*layout->codes, SectionKind::kU8MatrixPadded) ||
      !expect(*layout->ids, SectionKind::kU32VectorPadded) ||
      !expect(*layout->codebook, SectionKind::kFp32Matrix)) {
    return false;
  }

  if (layout->centroids->rows == 0 || layout->centroids->cols == 0) {
    set_error(err, err_cap, "'%s': centroids shape is empty", path);
    return false;
  }
  if (layout->cluster_index->rows != layout->centroids->rows) {
    set_error(err, err_cap, "'%s': cluster_index rows %llu != nlist %llu", path,
              static_cast<unsigned long long>(layout->cluster_index->rows),
              static_cast<unsigned long long>(layout->centroids->rows));
    return false;
  }
  const uint64_t m = layout->codes->cols;
  if (m == 0 || m > UINT32_MAX) {
    set_error(err, err_cap, "'%s': codes cols %llu is not in 1..2^32-1", path,
              static_cast<unsigned long long>(m));
    return false;
  }
  if (layout->ids->cols > 1) {
    set_error(err, err_cap, "'%s': ids has %llu columns, expected 1", path,
              static_cast<unsigned long long>(layout->ids->cols));
    return false;
  }
  if (layout->codes->rows == 0 || layout->codes->rows > UINT32_MAX) {
    set_error(err, err_cap, "'%s': codes rows %llu is not in 1..2^32-1", path,
              static_cast<unsigned long long>(layout->codes->rows));
    return false;
  }
  if (layout->ids->rows != layout->codes->rows) {
    set_error(err, err_cap, "'%s': ids rows %llu != codes rows %llu", path,
              static_cast<unsigned long long>(layout->ids->rows),
              static_cast<unsigned long long>(layout->codes->rows));
    return false;
  }
  const uint64_t dsub = layout->codebook->cols;
  const uint64_t dim = layout->centroids->cols;
  if (dsub == 0 || dim % m != 0 || dim / m != dsub) {
    set_error(err, err_cap,
              "'%s': centroids cols %llu, m %llu and codebook cols %llu disagree", path,
              static_cast<unsigned long long>(dim), static_cast<unsigned long long>(m),
              static_cast<unsigned long long>(dsub));
    return false;
  }
  if (layout->codebook->rows == 0 || layout->codebook->rows % m != 0) {
    set_error(err, err_cap, "'%s': codebook rows %llu is not m times kpq", path,
              static_cast<unsigned long long>(layout->codebook->rows));
    return false;
  }
  const uint64_t kpq = layout->codebook->rows / m;
  if (kpq == 0 || kpq > kMaxKpq) {
    set_error(err, err_cap, "'%s': kpq %llu is not in 1..%u", path,
              static_cast<unsigned long long>(kpq), kMaxKpq);
    return false;
  }
  const uint64_t nlist = layout->centroids->rows;
  if (nlist > UINT32_MAX) {
    set_error(err, err_cap, "'%s': nlist %llu does not fit a uint32", path,
              static_cast<unsigned long long>(nlist));
    return false;
  }

  layout->ntotal = layout->codes->rows;
  layout->dim = static_cast<uint32_t>(dim);
  layout->m = static_cast<uint32_t>(m);
  layout->kpq = static_cast<uint32_t>(kpq);
  layout->dsub = static_cast<uint32_t>(dsub);
  layout->nlist = static_cast<uint32_t>(nlist);
  return true;
}

// Reads the cluster index and checks the canonical layout: every block offset is
// derived from the previous block's length, the ids layout mirrors the codes
// layout, and the lengths sum to ntotal. Structural only; no codes, ids or
// float payload is read.
bool read_cluster_index(const char* path, const FileReader& file, IndexLayout* layout,
                        char* err, size_t err_cap) noexcept {
  const uint64_t nlist = layout->nlist;
  const uint64_t m = layout->m;
  layout->clusters = alloc_aligned<ClusterEntry>(static_cast<size_t>(nlist));
  if (!layout->clusters) {
    set_error(err, err_cap, "'%s': cannot allocate %llu cluster entries", path,
              static_cast<unsigned long long>(nlist));
    return false;
  }
  if (!file.read_at(layout->cluster_index->offset, layout->clusters.get(),
                    static_cast<size_t>(nlist * sizeof(ClusterEntry)), err, err_cap)) {
    return false;
  }

  const uint64_t stride_unit = m > 4 ? m : 4;
  uint64_t offset = 0;
  uint64_t total = 0;
  for (uint64_t i = 0; i < nlist; ++i) {
    const ClusterEntry& entry = layout->clusters.get()[i];
    if (entry.reserved != 0) {
      set_error(err, err_cap, "'%s': cluster %llu has reserved %u (must be 0)", path,
                static_cast<unsigned long long>(i), entry.reserved);
      return false;
    }
    if (entry.offset % kPageBytes != 0) {
      set_error(err, err_cap, "'%s': cluster %llu offset %llu is not page-aligned", path,
                static_cast<unsigned long long>(i),
                static_cast<unsigned long long>(entry.offset));
      return false;
    }
    if (entry.offset != offset) {
      set_error(err, err_cap, "'%s': cluster %llu offset %llu is not the canonical %llu", path,
                static_cast<unsigned long long>(i),
                static_cast<unsigned long long>(entry.offset),
                static_cast<unsigned long long>(offset));
      return false;
    }
    if (total > layout->ntotal || entry.length > layout->ntotal - total) {
      set_error(err, err_cap, "'%s': cluster lengths exceed ntotal %llu", path,
                static_cast<unsigned long long>(layout->ntotal));
      return false;
    }
    total += entry.length;
    offset = align_up_page(offset + entry.length * stride_unit);
  }
  if (total != layout->ntotal) {
    set_error(err, err_cap, "'%s': cluster lengths sum to %llu, ntotal is %llu", path,
              static_cast<unsigned long long>(total),
              static_cast<unsigned long long>(layout->ntotal));
    return false;
  }

  const ClusterEntry& last = layout->clusters.get()[nlist - 1];
  layout->codes_bytes = last.offset + static_cast<uint64_t>(last.length) * m;
  layout->ids_bytes = last.offset + static_cast<uint64_t>(last.length) * sizeof(uint32_t);
  if (layout->codes->bytes != layout->codes_bytes) {
    set_error(err, err_cap, "'%s': codes bytes %llu != canonical %llu", path,
              static_cast<unsigned long long>(layout->codes->bytes),
              static_cast<unsigned long long>(layout->codes_bytes));
    return false;
  }
  if (layout->ids->bytes != layout->ids_bytes) {
    set_error(err, err_cap, "'%s': ids bytes %llu != canonical %llu", path,
              static_cast<unsigned long long>(layout->ids->bytes),
              static_cast<unsigned long long>(layout->ids_bytes));
    return false;
  }
  return true;
}

// Values, not shapes, on buffers that are already in memory: every code byte
// below kpq, every id below ntotal and strictly ascending inside its block,
// centroids and codebook finite. The loader calls this once, after the single
// payload read, so inspecting an index for its budget scans no payload values.
bool validate_loaded(const char* path, const PackedIndex& index, char* err,
                     size_t err_cap) noexcept {
  if (!check_finite_values(path, kSecCentroids, index.centroids.get(),
                           static_cast<uint64_t>(index.nlist) * index.dim, err, err_cap) ||
      !check_finite_values(path, kSecCodebook, index.codebook.get(),
                           static_cast<uint64_t>(index.m) * index.kpq * index.dsub, err,
                           err_cap)) {
    return false;
  }

  // The per-block rules are owned by `validate_cluster_block`, shared with
  // the Phase 3 disk reader, so a block rejected here cannot be accepted
  // from the cache either.
  for (uint32_t c = 0; c < index.nlist; ++c) {
    const ClusterEntry& entry = index.cluster(c);
    if (!validate_cluster_block(path, c, index.codes_of(c), index.ids_of(c), entry.length,
                                index.kpq, index.m, index.ntotal, err, err_cap)) {
      return false;
    }
  }
  return true;
}

// Allocates and reads the payload sections by the offsets the structural
// inspector returned, so the resident load validates the structure once.
bool fill_index(const char* path, const FileReader& file, IndexStructure&& structure,
                PackedIndex* out, char* err, size_t err_cap) noexcept {
  assign_structure(std::move(structure), file.size(), out);

  out->centroids = alloc_aligned<float>(
      static_cast<size_t>(structure.centroids_bytes / sizeof(float)));
  out->centroids_scan = alloc_aligned<float>(
      static_cast<size_t>(structure.centroids_bytes / sizeof(float)));
  out->codes = alloc_aligned<uint8_t>(static_cast<size_t>(structure.codes_bytes));
  out->ids = alloc_aligned<uint32_t>(static_cast<size_t>(structure.ids_bytes / sizeof(uint32_t)));
  out->codebook = alloc_aligned<float>(
      static_cast<size_t>(structure.codebook_bytes / sizeof(float)));
  out->codebook_scan = alloc_aligned<float>(
      static_cast<size_t>(structure.codebook_bytes / sizeof(float)));
  if (!out->centroids || !out->centroids_scan || !out->clusters || !out->codes ||
      !out->ids || !out->codebook || !out->codebook_scan) {
    set_error(err, err_cap, "'%s': cannot allocate the index payload", path);
    return false;
  }
  if (!file.read_at(structure.centroids_offset, out->centroids.get(),
                    static_cast<size_t>(structure.centroids_bytes), err, err_cap) ||
      !file.read_at(structure.codes_offset, out->codes.get(),
                    static_cast<size_t>(structure.codes_bytes), err, err_cap) ||
      !file.read_at(structure.ids_offset, out->ids.get(),
                    static_cast<size_t>(structure.ids_bytes), err, err_cap) ||
      !file.read_at(structure.codebook_offset, out->codebook.get(),
                    static_cast<size_t>(structure.codebook_bytes), err, err_cap)) {
    return false;
  }
  // The file stays row-major; the AVX2 kernel's contiguous lanes come from
  // these copies, made once from the single payload read above.
  transpose_matrix(out->centroids.get(), out->centroids_scan.get(), out->nlist, out->dim);
  transpose_codebook(out->codebook.get(), out->codebook_scan.get(), out->m, out->kpq,
                     out->dsub);
  return true;
}

}  // namespace

bool inspect_packed_structure(const char* path, const FileReader& file,
                              IndexStructure* out, char* err,
                              size_t err_cap) noexcept {
  *out = IndexStructure{};
  ContainerView view;
  IndexLayout layout;
  if (!inspect_header(path, &view, &layout, err, err_cap) ||
      !read_cluster_index(path, file, &layout, err, err_cap)) {
    return false;
  }
  out->ntotal = layout.ntotal;
  out->dim = layout.dim;
  out->m = layout.m;
  out->kpq = layout.kpq;
  out->dsub = layout.dsub;
  out->nlist = layout.nlist;
  out->codes_offset = layout.codes->offset;
  out->codes_bytes = layout.codes_bytes;
  out->ids_offset = layout.ids->offset;
  out->ids_bytes = layout.ids_bytes;
  out->centroids_offset = layout.centroids->offset;
  out->centroids_bytes = layout.centroids->bytes;
  out->codebook_offset = layout.codebook->offset;
  out->codebook_bytes = layout.codebook->bytes;
  out->cluster_index_bytes = layout.cluster_index->bytes;
  out->payload_bytes = layout.centroids->bytes + layout.cluster_index->bytes +
                       layout.codes->bytes + layout.ids->bytes + layout.codebook->bytes;
  out->clusters = std::move(layout.clusters);
  return true;
}

bool inspect_packed_index(const char* path, PackedIndex* out, char* err,
                          size_t err_cap) noexcept {
  *out = PackedIndex{};
  FileReader file;
  IndexStructure structure;
  if (!file.open(path, err, err_cap) ||
      !inspect_packed_structure(path, file, &structure, err, err_cap)) {
    return false;
  }
  // The shape comes from the one structural inspector; the payload stays on
  // disk, so the budget decision reads no codes, ids or floats.
  assign_structure(std::move(structure), file.size(), out);
  return true;
}

bool load_packed_index(const char* path, PackedIndex* out, char* err, size_t err_cap) noexcept {
  *out = PackedIndex{};
  FileReader file;
  IndexStructure structure;
  if (!file.open(path, err, err_cap) ||
      !inspect_packed_structure(path, file, &structure, err, err_cap) ||
      !fill_index(path, file, std::move(structure), out, err, err_cap)) {
    return false;
  }
  // The payload has been read once; every value check now runs in memory.
  return validate_loaded(path, *out, err, err_cap);
}

uint64_t fixed_payload_bytes(const IndexStructure& structure) noexcept {
  return structure.centroids_bytes + structure.codebook_bytes +
         structure.cluster_index_bytes;
}

void transpose_matrix(const float* src, float* dst, uint32_t rows, uint32_t cols) noexcept {
  for (uint32_t row = 0; row < rows; ++row) {
    const float* source_row = src + static_cast<uint64_t>(row) * cols;
    for (uint32_t col = 0; col < cols; ++col) {
      dst[static_cast<uint64_t>(col) * rows + row] = source_row[col];
    }
  }
}

void transpose_codebook(const float* src, float* dst, uint32_t m, uint32_t kpq,
                        uint32_t dsub) noexcept {
  // One independent [entry][d] -> [d][entry] block per subspace.
  for (uint32_t j = 0; j < m; ++j) {
    const uint64_t base = static_cast<uint64_t>(j) * kpq * dsub;
    transpose_matrix(src + base, dst + base, kpq, dsub);
  }
}

IndexStructure structure_of(const PackedIndex& index) noexcept {
  IndexStructure out;
  out.ntotal = index.ntotal;
  out.dim = index.dim;
  out.m = index.m;
  out.kpq = index.kpq;
  out.dsub = index.dsub;
  out.nlist = index.nlist;
  out.codes_bytes = index.codes_bytes;
  out.ids_bytes = index.ids_bytes;
  out.payload_bytes = index.payload_bytes;
  out.centroids_bytes = static_cast<uint64_t>(index.nlist) * index.dim * sizeof(float);
  out.codebook_bytes =
      static_cast<uint64_t>(index.m) * index.kpq * index.dsub * sizeof(float);
  out.cluster_index_bytes = static_cast<uint64_t>(index.nlist) * sizeof(ClusterEntry);
  return out;
}

}  // namespace ivfpq
