#include "ivfpq/container.h"

#include <cmath>
#include <cstring>

#include <fcntl.h>
#include <unistd.h>

#include "ivfpq/io.h"

namespace ivfpq {

// The one page rounding, declared in container.h: the packer and both index
// loaders must agree on it.
uint64_t align_up_page(uint64_t value) noexcept {
  return (value + kPageBytes - 1) / kPageBytes * kPageBytes;
}

namespace {

// Reads a float section in bounded chunks and rejects any non-finite value; a
// NaN in the centroids or codebook would poison every distance in the LUT.
bool check_finite(const FileReader& file, const char* path, const SectionDesc& section,
                  char* err, size_t err_cap) noexcept {
  constexpr uint64_t kChunkBytes = 8192 * sizeof(float);  // 32 KiB
  float values[kChunkBytes / sizeof(float)];
  for (uint64_t base = 0; base < section.bytes; base += kChunkBytes) {
    const uint64_t remaining = section.bytes - base;
    const uint64_t bytes = remaining < kChunkBytes ? remaining : kChunkBytes;
    if (!file.read_at(section.offset + base, values, static_cast<size_t>(bytes), err, err_cap)) {
      return false;
    }
    for (uint64_t i = 0; i < bytes / sizeof(float); ++i) {
      if (!std::isfinite(static_cast<double>(values[i]))) {
        set_error(err, err_cap, "'%s': section '%s' has a non-finite value at float %llu", path,
                  section.name, static_cast<unsigned long long>(base / sizeof(float) + i));
        return false;
      }
    }
  }
  return true;
}

bool pwrite_all(int fd, const void* data, uint64_t bytes, uint64_t offset) noexcept {
  const char* cursor = static_cast<const char*>(data);
  while (bytes > 0) {
    const ssize_t wrote =
        ::pwrite(fd, cursor, static_cast<size_t>(bytes), static_cast<off_t>(offset));
    if (wrote <= 0) {
      return false;
    }
    cursor += wrote;
    offset += static_cast<uint64_t>(wrote);
    bytes -= static_cast<uint64_t>(wrote);
  }
  return true;
}

}  // namespace

bool check_assignment(const char* path, uint64_t index, uint32_t cluster, uint64_t nlist,
                      char* err, size_t err_cap) noexcept {
  if (cluster < nlist) {
    return true;
  }
  set_error(err, err_cap, "'%s': assignments[%llu] = %u is not a valid IVF cluster (nlist %llu)",
            path, static_cast<unsigned long long>(index), cluster,
            static_cast<unsigned long long>(nlist));
  return false;
}

bool check_code(const char* path, uint64_t index, uint32_t code, uint64_t kpq, uint64_t m,
                char* err, size_t err_cap) noexcept {
  if (code < kpq) {
    return true;
  }
  set_error(err, err_cap, "'%s': codes[%llu][%llu] = %u is not a valid PQ centroid (kpq %llu)",
            path, static_cast<unsigned long long>(index / m),
            static_cast<unsigned long long>(index % m), code,
            static_cast<unsigned long long>(kpq));
  return false;
}

bool validate_cluster_block(const char* path, uint32_t cluster, const uint8_t* codes,
                            const uint32_t* ids, uint32_t length, uint32_t kpq,
                            uint32_t m, uint64_t ntotal, char* err,
                            size_t err_cap) noexcept {
  for (uint32_t i = 0; i < length; ++i) {
    for (uint32_t j = 0; j < m; ++j) {
      const uint8_t code = codes[static_cast<uint64_t>(i) * m + j];
      if (code >= kpq) {
        set_error(err, err_cap,
                  "'%s': cluster %u codes[%u][%u] = %u is not a valid PQ centroid (kpq %u)",
                  path, cluster, i, j, code, kpq);
        return false;
      }
    }
    if (ids[i] >= ntotal) {
      set_error(err, err_cap, "'%s': cluster %u id %u is not below ntotal %llu", path, cluster,
                ids[i], static_cast<unsigned long long>(ntotal));
      return false;
    }
    if (i > 0 && ids[i] <= ids[i - 1]) {
      set_error(err, err_cap, "'%s': cluster %u ids are not sorted (%u after %u)", path, cluster,
                ids[i], ids[i - 1]);
      return false;
    }
  }
  return true;
}

const SectionDesc* ContainerView::find(const char* name) const noexcept {
  if (name == nullptr) {
    return nullptr;
  }
  for (uint32_t i = 0; i < header.section_count; ++i) {
    if (std::strncmp(sections[i].name, name, sizeof(sections[i].name)) == 0) {
      return &sections[i];
    }
  }
  return nullptr;
}

bool section_shape_matches_kind(const SectionDesc& section) noexcept {
  switch (static_cast<SectionKind>(section.kind)) {
    case SectionKind::kFp32Matrix: {
      if (section.rows == 0 || section.cols == 0 || section.bytes % sizeof(float) != 0) {
        return false;
      }
      const uint64_t elements = section.bytes / sizeof(float);
      return elements % section.cols == 0 && elements / section.cols == section.rows;
    }
    case SectionKind::kU8Matrix:
      if (section.rows == 0 || section.cols == 0) {
        return false;
      }
      return section.bytes % section.cols == 0 && section.bytes / section.cols == section.rows;
    case SectionKind::kU32Vector:
      return section.cols <= 1 && section.bytes % sizeof(uint32_t) == 0 &&
             section.bytes / sizeof(uint32_t) == section.rows;
    case SectionKind::kClusterIndex:
      return section.cols <= 1 && section.bytes % sizeof(ClusterEntry) == 0 &&
             section.bytes / sizeof(ClusterEntry) == section.rows;
    case SectionKind::kText:
      return section.rows == 0 && section.cols == 0 && section.bytes > 0;
    case SectionKind::kU8MatrixPadded:
      // `bytes >= rows * cols`, written as a division so that a wrapped product
      // cannot pass the check.
      return section.rows > 0 && section.cols > 0 && section.bytes / section.cols >= section.rows;
    case SectionKind::kU32VectorPadded:
      return section.rows > 0 && section.bytes / sizeof(uint32_t) >= section.rows;
  }
  return false;
}

bool load_container_header(const char* path, ContainerView* out, char* err,
                           size_t err_cap) noexcept {
  *out = ContainerView{};
  if (!host_is_little_endian()) {
    set_error(err, err_cap, "on-disk formats require a little-endian host");
    return false;
  }

  FileReader file;
  if (!file.open(path, err, err_cap)) {
    return false;
  }
  if (file.size() < kPageBytes) {
    set_error(err, err_cap, "'%s': %llu bytes is shorter than the 4096-byte header page", path,
              static_cast<unsigned long long>(file.size()));
    return false;
  }
  if (!file.read_at(0, &out->header, sizeof(ContainerHeader), err, err_cap)) {
    return false;
  }

  const ContainerHeader& header = out->header;
  if (!magic_matches(header.magic, kContainerMagic)) {
    set_error(err, err_cap, "'%s': bad magic (expected IVFPQC01)", path);
    return false;
  }
  if (header.version != kFormatVersion) {
    set_error(err, err_cap, "'%s': unsupported version %u (expected %u)", path, header.version,
              kFormatVersion);
    return false;
  }
  if (header.header_bytes != kPageBytes || header.page_bytes != kPageBytes) {
    set_error(err, err_cap, "'%s': header_bytes/page_bytes are %u/%u, expected 4096/4096", path,
              header.header_bytes, header.page_bytes);
    return false;
  }
  if (header.section_count == 0 || header.section_count > kMaxSections) {
    set_error(err, err_cap, "'%s': section_count %u is out of range (1..%u)", path,
              header.section_count, kMaxSections);
    return false;
  }
  if (header.section_table_offset != sizeof(ContainerHeader)) {
    set_error(err, err_cap, "'%s': section_table_offset %llu != 64", path,
              static_cast<unsigned long long>(header.section_table_offset));
    return false;
  }
  if (header.section_table_bytes !=
      static_cast<uint64_t>(header.section_count) * sizeof(SectionDesc)) {
    set_error(err, err_cap, "'%s': section_table_bytes %llu != section_count * 64", path,
              static_cast<unsigned long long>(header.section_table_bytes));
    return false;
  }
  if (header.file_bytes != file.size()) {
    set_error(err, err_cap, "'%s': file is %llu bytes, header says %llu", path,
              static_cast<unsigned long long>(file.size()),
              static_cast<unsigned long long>(header.file_bytes));
    return false;
  }
  if (header.kind != static_cast<uint32_t>(ContainerKind::kTrainBundle) &&
      header.kind != static_cast<uint32_t>(ContainerKind::kPackedIndex)) {
    set_error(err, err_cap, "'%s': unknown container kind %u", path, header.kind);
    return false;
  }
  if (!file.read_at(header.section_table_offset, out->sections,
                    static_cast<size_t>(header.section_table_bytes), err, err_cap)) {
    return false;
  }

  for (uint32_t i = 0; i < header.section_count; ++i) {
    const SectionDesc& section = out->sections[i];
    if (section.name[0] == '\0') {
      set_error(err, err_cap, "'%s': section %u has an empty name", path, i);
      return false;
    }
    if (section.flags != 0) {
      set_error(err, err_cap, "'%s': section '%s' has flags %u (reserved, must be 0)", path,
                section.name, section.flags);
      return false;
    }
    if (section.offset < kPageBytes || section.offset % kPageBytes != 0) {
      set_error(err, err_cap, "'%s': section '%s' offset %llu is not page-aligned", path,
                section.name, static_cast<unsigned long long>(section.offset));
      return false;
    }
    if (section.bytes == 0 || section.offset > header.file_bytes ||
        section.bytes > header.file_bytes - section.offset) {
      set_error(err, err_cap, "'%s': section '%s' [%llu, +%llu) is outside the file", path,
                section.name, static_cast<unsigned long long>(section.offset),
                static_cast<unsigned long long>(section.bytes));
      return false;
    }
    if (!section_shape_matches_kind(section)) {
      set_error(err, err_cap, "'%s': section '%s' bytes/shape disagree for kind %s", path,
                section.name, section_kind_name(static_cast<SectionKind>(section.kind)));
      return false;
    }
  }
  return true;
}

bool write_container(const char* path, ContainerKind kind, const SectionInput* sections,
                     uint32_t count, char* err, size_t err_cap) noexcept {
  if (count == 0 || count > kMaxSections) {
    set_error(err, err_cap, "'%s': section count %u is out of range (1..%u)", path, count,
              kMaxSections);
    return false;
  }
  uint64_t offsets[kMaxSections] = {};
  uint64_t cursor = kPageBytes;
  for (uint32_t i = 0; i < count; ++i) {
    const SectionInput& section = sections[i];
    if (section.name == nullptr || section.name[0] == '\0') {
      set_error(err, err_cap, "'%s': section %u has an empty name", path, i);
      return false;
    }
    if (std::strlen(section.name) >= sizeof(SectionDesc::name)) {
      set_error(err, err_cap, "'%s': section name '%s' does not fit 24 bytes", path, section.name);
      return false;
    }
    if (section.payload == nullptr || section.bytes == 0) {
      set_error(err, err_cap, "'%s': section '%s' has no payload", path, section.name);
      return false;
    }
    if (section.bytes > UINT64_MAX - (kPageBytes - 1)) {
      set_error(err, err_cap, "'%s': section '%s' is too large to page-align", path,
                section.name);
      return false;
    }
    offsets[i] = align_up_page(cursor);
    cursor = offsets[i] + section.bytes;
  }
  const uint64_t file_bytes = cursor;

  int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC
#if defined(O_CLOEXEC)
                            | O_CLOEXEC
#endif
                  ,
                  0644);
  if (fd < 0) {
    set_error(err, err_cap, "'%s': cannot create the file", path);
    return false;
  }
  const auto fail = [&](const char* what) -> bool {
    ::close(fd);
    ::unlink(path);
    set_error(err, err_cap, "'%s': %s", path, what);
    return false;
  };

  const auto fail_section = [&](const char* name) -> bool {
    ::close(fd);
    ::unlink(path);
    set_error(err, err_cap, "'%s': section '%s' bytes/shape disagree for its kind", path, name);
    return false;
  };
  if (::ftruncate(fd, static_cast<off_t>(file_bytes)) != 0) {
    return fail("cannot size the file");
  }

  ContainerHeader header {};
  std::memcpy(header.magic, kContainerMagic, sizeof(header.magic));
  header.version = kFormatVersion;
  header.header_bytes = kPageBytes;
  header.page_bytes = kPageBytes;
  header.section_count = count;
  header.file_bytes = file_bytes;
  header.section_table_offset = sizeof(ContainerHeader);
  header.section_table_bytes = static_cast<uint64_t>(count) * sizeof(SectionDesc);
  header.kind = static_cast<uint32_t>(kind);
  if (!pwrite_all(fd, &header, sizeof(header), 0)) {
    return fail("cannot write the header page");
  }

  for (uint32_t i = 0; i < count; ++i) {
    const SectionInput& section = sections[i];
    SectionDesc desc {};
    std::memcpy(desc.name, section.name, std::strlen(section.name));
    desc.kind = static_cast<uint32_t>(section.kind);
    desc.flags = 0;
    desc.offset = offsets[i];
    desc.bytes = section.bytes;
    desc.rows = section.rows;
    desc.cols = section.cols;
    // The writer cannot emit a file its own loader rejects: the shape rule
    // runs before the section is written.
    if (!section_shape_matches_kind(desc)) {
      return fail_section(section.name);
    }
    const uint64_t table_offset = sizeof(ContainerHeader) + static_cast<uint64_t>(i) * sizeof(SectionDesc);
    if (!pwrite_all(fd, &desc, sizeof(desc), table_offset) ||
        !pwrite_all(fd, section.payload, section.bytes, offsets[i])) {
      return fail("cannot write a section");
    }
  }
  if (::close(fd) != 0) {
    ::unlink(path);
    set_error(err, err_cap, "'%s': cannot flush the file", path);
    return false;
  }
  return true;
}

bool check_finite_values(const char* path, const char* section, const float* values,
                         uint64_t count, char* err, size_t err_cap) noexcept {
  for (uint64_t i = 0; i < count; ++i) {
    if (!std::isfinite(static_cast<double>(values[i]))) {
      set_error(err, err_cap, "'%s': section '%s' has a non-finite value at float %llu", path,
                section, static_cast<unsigned long long>(i));
      return false;
    }
  }
  return true;
}

bool derive_train_bundle(const char* path, const ContainerView& view, TrainBundleInfo* out,
                         char* err, size_t err_cap) noexcept {
  *out = TrainBundleInfo{};
  if (view.header.kind != static_cast<uint32_t>(ContainerKind::kTrainBundle)) {
    set_error(err, err_cap, "'%s': container kind is %u, not a train bundle (kind 0)", path,
              view.header.kind);
    return false;
  }
  const SectionDesc* centroids = view.find(kSecCentroids);
  const SectionDesc* codebook = view.find(kSecCodebook);
  const SectionDesc* assignments = view.find(kSecAssignments);
  const SectionDesc* codes = view.find(kSecCodes);
  if (centroids == nullptr || codebook == nullptr || assignments == nullptr ||
      codes == nullptr) {
    set_error(err, err_cap,
              "'%s': train bundle is missing one of centroids/codebook/assignments/codes", path);
    return false;
  }
  if (codes->rows == 0 || codes->rows > UINT32_MAX) {
    set_error(err, err_cap, "'%s': codes rows %llu is not in 1..2^32-1", path,
              static_cast<unsigned long long>(codes->rows));
    return false;
  }
  if (assignments->rows != codes->rows) {
    set_error(err, err_cap, "'%s': assignments rows %llu != codes rows %llu", path,
              static_cast<unsigned long long>(assignments->rows),
              static_cast<unsigned long long>(codes->rows));
    return false;
  }
  const uint64_t m = codes->cols;
  if (m == 0) {
    set_error(err, err_cap, "'%s': codes have zero subspaces", path);
    return false;
  }
  const uint64_t dsub = codebook->cols;
  // Division, not `dsub * m`: both values come from the header.
  if (dsub == 0 || centroids->cols % m != 0 || centroids->cols / m != dsub) {
    set_error(err, err_cap, "'%s': codebook cols %llu and m %llu do not split dim %llu", path,
              static_cast<unsigned long long>(dsub), static_cast<unsigned long long>(m),
              static_cast<unsigned long long>(centroids->cols));
    return false;
  }
  if (codebook->rows == 0 || codebook->rows % m != 0) {
    set_error(err, err_cap, "'%s': codebook rows %llu is not m=%llu times kpq", path,
              static_cast<unsigned long long>(codebook->rows),
              static_cast<unsigned long long>(m));
    return false;
  }
  const uint64_t kpq = codebook->rows / m;
  if (kpq == 0 || kpq > 256) {
    set_error(err, err_cap, "'%s': kpq %llu is not in 1..256 (codes are one byte)", path,
              static_cast<unsigned long long>(kpq));
    return false;
  }
  const uint64_t nlist = centroids->rows;
  if (nlist == 0 || nlist > UINT32_MAX) {
    set_error(err, err_cap, "'%s': nlist %llu is not in 1..2^32-1", path,
              static_cast<unsigned long long>(nlist));
    return false;
  }
  out->ntotal = codes->rows;
  out->dim = static_cast<uint32_t>(centroids->cols);
  out->nlist = nlist;
  out->m = m;
  out->kpq = kpq;
  out->dsub = dsub;
  return true;
}

bool validate_train_values(const char* path, const TrainBundleInfo& info,
                           const uint32_t* assignments, const uint8_t* codes, char* err,
                           size_t err_cap) noexcept {
  for (uint64_t i = 0; i < info.ntotal; ++i) {
    if (!check_assignment(path, i, assignments[i], info.nlist, err, err_cap)) {
      return false;
    }
  }
  for (uint64_t i = 0; i < info.ntotal * info.m; ++i) {
    if (!check_code(path, i, codes[i], info.kpq, info.m, err, err_cap)) {
      return false;
    }
  }
  return true;
}

bool validate_train_bundle_internal(const char* path, const ContainerView& view,
                                    TrainBundleInfo* out, char* err, size_t err_cap) noexcept {
  if (!derive_train_bundle(path, view, out, err, err_cap)) {
    return false;
  }
  const SectionDesc* centroids = view.find(kSecCentroids);
  const SectionDesc* codebook = view.find(kSecCodebook);
  const SectionDesc* assignments = view.find(kSecAssignments);
  const SectionDesc* codes = view.find(kSecCodes);
  const uint64_t nlist = out->nlist;
  const uint64_t m = out->m;
  const uint64_t kpq = out->kpq;

  FileReader file;
  if (!file.open(path, err, err_cap)) {
    return false;
  }
  if (!check_finite(file, path, *centroids, err, err_cap) ||
      !check_finite(file, path, *codebook, err, err_cap)) {
    return false;
  }

  // Values, not just shapes: both arrays are used as subscripts by the packer.
  constexpr uint64_t kChunkU32 = 8192;  // 32 KiB
  uint32_t clusters[kChunkU32];
  for (uint64_t base = 0; base < assignments->rows; base += kChunkU32) {
    const uint64_t remaining = assignments->rows - base;
    const uint64_t count = remaining < kChunkU32 ? remaining : kChunkU32;
    if (!file.read_at(assignments->offset + base * sizeof(uint32_t), clusters,
                      static_cast<size_t>(count * sizeof(uint32_t)), err, err_cap)) {
      return false;
    }
    for (uint64_t i = 0; i < count; ++i) {
      if (!check_assignment(path, base + i, clusters[i], nlist, err, err_cap)) {
        return false;
      }
    }
  }

  constexpr uint64_t kChunkU8 = 32768;  // 32 KiB
  uint8_t code_bytes[kChunkU8];
  for (uint64_t base = 0; base < codes->bytes; base += kChunkU8) {
    const uint64_t remaining = codes->bytes - base;
    const uint64_t count = remaining < kChunkU8 ? remaining : kChunkU8;
    if (!file.read_at(codes->offset + base, code_bytes, static_cast<size_t>(count), err,
                      err_cap)) {
      return false;
    }
    for (uint64_t i = 0; i < count; ++i) {
      if (!check_code(path, base + i, code_bytes[i], kpq, m, err, err_cap)) {
        return false;
      }
    }
  }
  return true;
}

bool validate_train_bundle(const char* path, const ContainerView& view,
                           const VectorSet& vectors, char* err, size_t err_cap) noexcept {
  TrainBundleInfo info {};
  if (!validate_train_bundle_internal(path, view, &info, err, err_cap)) {
    return false;
  }
  if (info.dim != vectors.dim) {
    set_error(err, err_cap, "'%s': centroid dim %u != dataset dim %u", path, info.dim,
              vectors.dim);
    return false;
  }
  if (info.ntotal != vectors.ntotal) {
    set_error(err, err_cap, "'%s': codes rows %llu != dataset ntotal %llu", path,
              static_cast<unsigned long long>(info.ntotal),
              static_cast<unsigned long long>(vectors.ntotal));
    return false;
  }
  return true;
}

}  // namespace ivfpq
