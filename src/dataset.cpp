#include "ivfpq/dataset.h"

#include <cstring>

#include "ivfpq/clock.h"
#include "ivfpq/io.h"

namespace ivfpq {
namespace {

constexpr uint64_t kMaxVectors = 1ull << 32;  // ids are uint32 everywhere

// Validates a payload size against the addressable size_t space before
// allocating. 64-bit hosts pass trivially; the check is here so that the loader
// fails cleanly instead of overflowing when built for a 32-bit target.
bool fits_memory(uint64_t elements, uint64_t element_bytes) noexcept {
  const uint64_t limit = static_cast<uint64_t>(SIZE_MAX) / element_bytes;
  return elements <= limit;
}

bool check_vector_set_header(const char* path, const VectorSetHeader& header, uint64_t file_size,
                             char* err, size_t err_cap) noexcept {
  if (!magic_matches(header.magic, kVectorSetMagic)) {
    set_error(err, err_cap, "'%s': bad magic (expected IVFPQVEC)", path);
    return false;
  }
  if (header.version != kFormatVersion) {
    set_error(err, err_cap, "'%s': unsupported version %u (expected %u)", path, header.version,
              kFormatVersion);
    return false;
  }
  if (header.header_bytes != sizeof(VectorSetHeader) ||
      header.payload_offset != sizeof(VectorSetHeader)) {
    set_error(err, err_cap, "'%s': header_bytes/payload_offset are %u/%llu, expected 64/64", path,
              header.header_bytes, static_cast<unsigned long long>(header.payload_offset));
    return false;
  }
  if ((header.flags & ~kVectorSetFlagNormalized) != 0) {
    set_error(err, err_cap, "'%s': flags %u has bits outside bit0", path, header.flags);
    return false;
  }
  if (header.dim == 0) {
    set_error(err, err_cap, "'%s': dim is zero", path);
    return false;
  }
  if (header.dtype != static_cast<uint32_t>(DataType::kFp32)) {
    set_error(err, err_cap, "'%s': dtype %u is not fp32", path, header.dtype);
    return false;
  }
  if (header.metric != static_cast<uint32_t>(Metric::kSquaredL2)) {
    set_error(err, err_cap, "'%s': metric %u is not squared L2", path, header.metric);
    return false;
  }
  if (header.ntotal == 0 || header.ntotal > kMaxVectors) {
    set_error(err, err_cap, "'%s': ntotal %llu is out of range", path,
              static_cast<unsigned long long>(header.ntotal));
    return false;
  }
  if (!fits_memory(header.ntotal, static_cast<uint64_t>(header.dim) * sizeof(float))) {
    set_error(err, err_cap, "'%s': payload of %llu x %u fp32 values does not fit in memory", path,
              static_cast<unsigned long long>(header.ntotal), header.dim);
    return false;
  }
  const uint64_t expected_bytes = header.ntotal * header.dim * sizeof(float);
  if (header.payload_bytes != expected_bytes) {
    set_error(err, err_cap, "'%s': payload_bytes %llu != ntotal * dim * 4 = %llu", path,
              static_cast<unsigned long long>(header.payload_bytes),
              static_cast<unsigned long long>(expected_bytes));
    return false;
  }
  if (file_size != header.payload_offset + header.payload_bytes) {
    set_error(err, err_cap, "'%s': file is %llu bytes, header describes %llu", path,
              static_cast<unsigned long long>(file_size),
              static_cast<unsigned long long>(header.payload_offset + header.payload_bytes));
    return false;
  }
  return true;
}

bool check_ground_truth_header(const char* path, const GroundTruthHeader& header,
                               uint64_t file_size, char* err, size_t err_cap) noexcept {
  if (!magic_matches(header.magic, kGroundTruthMagic)) {
    set_error(err, err_cap, "'%s': bad magic (expected IVFPQGT1)", path);
    return false;
  }
  if (header.version != kFormatVersion) {
    set_error(err, err_cap, "'%s': unsupported version %u (expected %u)", path, header.version,
              kFormatVersion);
    return false;
  }
  if (header.header_bytes != sizeof(GroundTruthHeader) ||
      header.payload_offset != sizeof(GroundTruthHeader)) {
    set_error(err, err_cap, "'%s': header_bytes/payload_offset are %u/%llu, expected 64/64", path,
              header.header_bytes, static_cast<unsigned long long>(header.payload_offset));
    return false;
  }
  if (header.dim == 0 || header.k == 0 || header.k > kMaxTopK) {
    set_error(err, err_cap, "'%s': dim/k are %u/%u (k must be 1..%u)", path, header.dim, header.k,
              kMaxTopK);
    return false;
  }
  if (header.nq == 0) {
    set_error(err, err_cap, "'%s': nq is zero", path);
    return false;
  }
  if (header.metric != static_cast<uint32_t>(Metric::kSquaredL2)) {
    set_error(err, err_cap, "'%s': metric %u is not squared L2", path, header.metric);
    return false;
  }
  if (header.nq > UINT64_MAX / header.k) {
    set_error(err, err_cap, "'%s': nq * k overflows 64 bits", path);
    return false;
  }
  const uint64_t records = header.nq * header.k;
  // The payload is a record array: nq * k records of 8 bytes, two parallel
  // arrays of 4 bytes each. Checking dims here would size the wrong thing.
  if (!fits_memory(records, sizeof(uint32_t)) || !fits_memory(records, sizeof(float))) {
    set_error(err, err_cap, "'%s': %llu records do not fit in the address space", path,
              static_cast<unsigned long long>(records));
    return false;
  }
  const uint64_t expected_bytes = records * sizeof(GroundTruthRecord);
  if (header.payload_bytes != expected_bytes) {
    set_error(err, err_cap, "'%s': payload_bytes %llu != nq * k * 8 = %llu", path,
              static_cast<unsigned long long>(header.payload_bytes),
              static_cast<unsigned long long>(expected_bytes));
    return false;
  }
  if (file_size != header.payload_offset + header.payload_bytes) {
    set_error(err, err_cap, "'%s': file is %llu bytes, header describes %llu", path,
              static_cast<unsigned long long>(file_size),
              static_cast<unsigned long long>(header.payload_offset + header.payload_bytes));
    return false;
  }
  return true;
}

}  // namespace

bool read_vector_set_header(const char* path, VectorSetHeader* out, char* err,
                            size_t err_cap) noexcept {
  *out = VectorSetHeader{};
  if (!host_is_little_endian()) {
    set_error(err, err_cap, "on-disk formats require a little-endian host");
    return false;
  }

  FileReader file;
  if (!file.open(path, err, err_cap)) {
    return false;
  }
  if (file.size() < sizeof(VectorSetHeader)) {
    set_error(err, err_cap, "'%s': %llu bytes is shorter than the 64-byte header", path,
              static_cast<unsigned long long>(file.size()));
    return false;
  }
  if (!file.read_at(0, out, sizeof(*out), err, err_cap)) {
    return false;
  }
  return check_vector_set_header(path, *out, file.size(), err, err_cap);
}

bool load_vector_set(const char* path, VectorSet* out, char* err, size_t err_cap) noexcept {
  *out = VectorSet{};
  VectorSetHeader header {};
  if (!read_vector_set_header(path, &header, err, err_cap)) {
    return false;
  }

  FileReader file;
  if (!file.open(path, err, err_cap)) {
    return false;
  }
  out->data = alloc_aligned<float>(static_cast<size_t>(header.ntotal * header.dim));
  if (!out->data) {
    set_error(err, err_cap, "'%s': cannot allocate %llu payload bytes", path,
              static_cast<unsigned long long>(header.payload_bytes));
    return false;
  }
  if (!file.read_at(header.payload_offset, out->data.get(),
                    static_cast<size_t>(header.payload_bytes), err, err_cap)) {
    out->data.reset();
    return false;
  }
  out->ntotal = header.ntotal;
  out->dim = header.dim;
  out->flags = header.flags;
  out->payload_offset = header.payload_offset;
  out->payload_bytes = header.payload_bytes;
  return true;
}

bool read_ground_truth_header(const char* path, GroundTruthHeader* out, char* err,
                              size_t err_cap) noexcept {
  *out = GroundTruthHeader{};
  if (!host_is_little_endian()) {
    set_error(err, err_cap, "on-disk formats require a little-endian host");
    return false;
  }

  FileReader file;
  if (!file.open(path, err, err_cap)) {
    return false;
  }
  if (file.size() < sizeof(GroundTruthHeader)) {
    set_error(err, err_cap, "'%s': %llu bytes is shorter than the 64-byte header", path,
              static_cast<unsigned long long>(file.size()));
    return false;
  }
  if (!file.read_at(0, out, sizeof(*out), err, err_cap)) {
    return false;
  }
  return check_ground_truth_header(path, *out, file.size(), err, err_cap);
}

bool load_ground_truth(const char* path, GroundTruth* out, char* err, size_t err_cap) noexcept {
  *out = GroundTruth{};
  GroundTruthHeader header {};
  if (!read_ground_truth_header(path, &header, err, err_cap)) {
    return false;
  }

  FileReader file;
  if (!file.open(path, err, err_cap)) {
    return false;
  }
  const uint64_t records = header.nq * header.k;
  out->ids = alloc_aligned<uint32_t>(static_cast<size_t>(records));
  out->dists = alloc_aligned<float>(static_cast<size_t>(records));
  if (!out->ids || !out->dists) {
    set_error(err, err_cap, "'%s': cannot allocate %llu records", path,
              static_cast<unsigned long long>(records));
    return false;
  }

  // Unpack the interleaved {id, dist2} records in bounded chunks so the loader
  // never needs a second copy of the payload.
  constexpr size_t kRecordsPerChunk = 4096;
  AlignedBuf<GroundTruthRecord> chunk = alloc_aligned<GroundTruthRecord>(kRecordsPerChunk);
  if (!chunk) {
    set_error(err, err_cap, "'%s': cannot allocate unpack buffer", path);
    return false;
  }
  for (uint64_t base = 0; base < records; base += kRecordsPerChunk) {
    const uint64_t count64 = records - base < kRecordsPerChunk ? records - base : kRecordsPerChunk;
    const size_t count = static_cast<size_t>(count64);
    if (!file.read_at(header.payload_offset + base * sizeof(GroundTruthRecord), chunk.get(),
                      count * sizeof(GroundTruthRecord), err, err_cap)) {
      return false;
    }
    for (size_t i = 0; i < count; ++i) {
      out->ids.get()[base + i] = chunk.get()[i].id;
      out->dists.get()[base + i] = chunk.get()[i].dist2;
    }
  }
  out->nq = header.nq;
  out->dim = header.dim;
  out->k = header.k;
  return true;
}

bool load_query_set(const char* queries_path, const char* gt_path, uint32_t dim,
                    uint64_t ntotal, uint32_t wanted_k, QuerySet* out, char* err,
                    size_t err_cap) noexcept {
  *out = QuerySet{};
  uint64_t started_ns = now_ns();
  if (!load_vector_set(queries_path, &out->queries, err, err_cap)) {
    return false;
  }
  out->queries_ns = now_ns() - started_ns;
  if (out->queries.dim != dim) {
    set_error(err, err_cap, "query dim %u != corpus dim %u", out->queries.dim, dim);
    return false;
  }

  started_ns = now_ns();
  if (!load_ground_truth(gt_path, &out->gt, err, err_cap)) {
    return false;
  }
  out->gt_ns = now_ns() - started_ns;
  if (out->gt.dim != dim) {
    set_error(err, err_cap, "ground truth dim %u != corpus dim %u", out->gt.dim, dim);
    return false;
  }
  if (out->gt.nq != out->queries.ntotal) {
    set_error(err, err_cap, "ground truth has %llu queries, query set has %llu",
              static_cast<unsigned long long>(out->gt.nq),
              static_cast<unsigned long long>(out->queries.ntotal));
    return false;
  }
  if (out->gt.k > ntotal) {
    set_error(err, err_cap, "ground truth k=%u exceeds ntotal %llu", out->gt.k,
              static_cast<unsigned long long>(ntotal));
    return false;
  }
  if (out->gt.k < wanted_k) {
    set_error(err, err_cap, "ground truth stores k=%u, --k=%u", out->gt.k, wanted_k);
    return false;
  }
  for (uint64_t query = 0; query < out->gt.nq; ++query) {
    const uint32_t* ids = out->gt.ids_for(query);
    const float* dists = out->gt.dists_for(query);
    for (uint32_t i = 0; i < out->gt.k; ++i) {
      if (ids[i] >= ntotal) {
        set_error(err, err_cap,
                  "ground truth query %llu references id %u >= ntotal %llu",
                  static_cast<unsigned long long>(query), ids[i],
                  static_cast<unsigned long long>(ntotal));
        return false;
      }
      if (i > 0) {
        const bool ordered = dists[i - 1] < dists[i] ||
                             (dists[i - 1] == dists[i] && ids[i - 1] < ids[i]);
        if (!ordered) {
          set_error(err, err_cap, "ground truth query %llu is not ordered by (dist2, id)",
                    static_cast<unsigned long long>(query));
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace ivfpq
