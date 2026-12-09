// On-disk formats for the disk-backed IVF-PQ engine.
//
// All integers and floats are little-endian; every struct below is packed with
// natural alignment so that no field padding is inserted (static_assert'ed).
// Timestamps / checksums are intentionally absent from the hot-path structs:
// integrity lives in the generator's manifest.json, validation lives in
// `validate_*` in the loaders.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ivfpq {

// ---------------------------------------------------------------------------
// Common constants
// ---------------------------------------------------------------------------

inline constexpr uint32_t kFormatVersion = 1;
inline constexpr uint64_t kPageBytes = 4096;

// The one MB conversion for the printed bench keys, so the disk tool and the
// Phase 1 baselines report the same units.
inline double bytes_to_mb(uint64_t bytes) noexcept {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}
inline constexpr uint32_t kMaxSections = 32;
inline constexpr uint32_t kMaxTopK = 64;

// Section names. Train bundles and packed indexes share this vocabulary; the
// generator and the C++ loader must agree on these strings exactly.
inline constexpr char kSecParams[] = "params";
inline constexpr char kSecCentroids[] = "centroids";
inline constexpr char kSecCodebook[] = "codebook";
inline constexpr char kSecAssignments[] = "assignments";
inline constexpr char kSecCodes[] = "codes";
inline constexpr char kSecIds[] = "ids";
inline constexpr char kSecClusterIndex[] = "cluster_index";

inline constexpr char kVectorSetMagic[8] = {'I', 'V', 'F', 'P', 'Q', 'V', 'E', 'C'};
inline constexpr char kGroundTruthMagic[8] = {'I', 'V', 'F', 'P', 'Q', 'G', 'T', '1'};
inline constexpr char kContainerMagic[8] = {'I', 'V', 'F', 'P', 'Q', 'C', '0', '1'};

enum class Metric : uint32_t { kSquaredL2 = 0 };
enum class DataType : uint32_t { kFp32 = 0 };

// Bit 0 of a vector set's `flags`: every row is L2-normalised. No other bit is
// defined in v1; a loader rejects unknown bits instead of ignoring them.
inline constexpr uint32_t kVectorSetFlagNormalized = 1u;

enum class SectionKind : uint32_t {
  kFp32Matrix = 1,    // rows * cols fp32, row-major
  kU8Matrix = 2,      // rows * cols uint8, row-major
  kU32Vector = 3,     // rows uint32
  kClusterIndex = 4,  // rows * ClusterEntry
  kText = 5,          // UTF-8, NUL-terminated, cols == 0
  // Padded storage for the packed index: `bytes >= rows * cols` (u8) or
  // `bytes >= rows * 4` (u32). The cluster index fixes the exact layout; the
  // padding exists so that every posting list starts on a page boundary.
  kU8MatrixPadded = 6,
  kU32VectorPadded = 7,
};

enum class ContainerKind : uint32_t {
  kTrainBundle = 0,  // centroids + codebook + assignments + codes
  kPackedIndex = 1,  // loader-ready index (produced in Phase 2)
};

// ---------------------------------------------------------------------------
// Vector set: `<name>.vset`
// ---------------------------------------------------------------------------
//
//   off  size  field
//     0     8  magic "IVFPQVEC"
//     8     4  version
//    12     4  header_bytes (64)
//    16     8  ntotal
//    24     4  dim
//    28     4  dtype      (0 = fp32)
//    32     8  payload_bytes = ntotal * dim * sizeof(float)
//    40     8  payload_offset (64, page alignment not required)
//    48     4  metric     (0 = squared L2)
//    52     4  flags      (bit0: every row is L2-normalised, other bits 0)
//    56     8  reserved   (0)
//
// Payload: ntotal rows of `dim` fp32 values, row-major, no padding. Row index
// is the vector id used everywhere else in the system (u32).
struct VectorSetHeader {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint64_t ntotal;
  uint32_t dim;
  uint32_t dtype;
  uint64_t payload_bytes;
  uint64_t payload_offset;
  uint32_t metric;
  uint32_t flags;
  uint64_t reserved;
};
static_assert(sizeof(VectorSetHeader) == 64, "VectorSetHeader must be 64 bytes");

// ---------------------------------------------------------------------------
// Ground truth: `<name>.igt`
// ---------------------------------------------------------------------------
//
//   off  size  field
//     0     8  magic "IVFPQGT1"
//     8     4  version
//    12     4  header_bytes (64)
//    16     8  nq
//    24     4  dim
//    28     4  k
//    32     8  payload_bytes = nq * k * 8
//    40     8  payload_offset (64)
//    48     4  metric     (0 = squared L2)
//    52     4  reserved   (0)
//    56     8  reserved   (0)
//
// Payload: nq blocks of k records, each record {uint32 id, float dist2},
// ordered ascending by (dist2, id) with `id` breaking ties. Recall is compared
// as a set, but the ordering keeps ground truth and engine output comparable
// byte-for-byte when distances tie. A loader also requires k <= ntotal of the
// vector set it is used with, so a deeper-than-corpus ground truth is rejected.
struct GroundTruthHeader {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint64_t nq;
  uint32_t dim;
  uint32_t k;
  uint64_t payload_bytes;
  uint64_t payload_offset;
  uint32_t metric;
  uint32_t reserved;
  uint64_t reserved2;
};
static_assert(sizeof(GroundTruthHeader) == 64, "GroundTruthHeader must be 64 bytes");

struct GroundTruthRecord {
  uint32_t id;
  float dist2;
};
static_assert(sizeof(GroundTruthRecord) == 8, "GroundTruthRecord must be 8 bytes");

// ---------------------------------------------------------------------------
// Sectioned container: `train.ivfpq`, later `index.ivfpq`
// ---------------------------------------------------------------------------
//
// One 4096-byte header page followed by a section table, then payloads. Every
// section payload starts on a 4096-byte boundary so that a single posting list
// can be read with one page-aligned extent and later mmap'ed/madvise'd on its
// own. The table itself lives at offset 64 and is copied into memory on load.
//
//   off  size  field
//     0     8  magic "IVFPQC01"
//     8     4  version
//    12     4  header_bytes (4096)
//    16     4  page_bytes   (4096)
//    20     4  section_count
//    24     8  file_bytes
//    32     8  section_table_offset (64)
//    40     8  section_table_bytes  (section_count * 64)
//    48     4  kind (0 = train bundle, 1 = packed index)
//    52     4  reserved
//    56     8  reserved
//
//   4096  ...  section payloads
struct ContainerHeader {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint32_t page_bytes;
  uint32_t section_count;
  uint64_t file_bytes;
  uint64_t section_table_offset;
  uint64_t section_table_bytes;
  uint32_t kind;
  uint32_t reserved;
  uint64_t reserved2;
};
static_assert(sizeof(ContainerHeader) == 64, "ContainerHeader must be 64 bytes");

// One table entry. `name` is NUL-padded ASCII, exactly these bytes are allowed
// to be non-zero; `offset`/`bytes` describe the raw payload; `rows`/`cols` give
// the logical matrix shape (0 for text blobs, cols == 1 for vectors). `flags`
// is reserved in v1 and must be 0. Padded sections advertise their logical
// shape; their `bytes` include the inter-block page padding.
struct SectionDesc {
  char name[24];
  uint32_t kind;
  uint32_t flags;
  uint64_t offset;
  uint64_t bytes;
  uint64_t rows;
  uint64_t cols;
};
static_assert(sizeof(SectionDesc) == 64, "SectionDesc must be 64 bytes");

// IVF posting-list directory entry, laid out as `nlist` consecutive records.
// `offset` is relative to the start of the `codes` payload and is always a
// multiple of kPageBytes; `length` counts vectors (PQ codes), not bytes.
struct ClusterEntry {
  uint64_t offset;
  uint32_t length;
  uint32_t reserved;
};
static_assert(sizeof(ClusterEntry) == 16, "ClusterEntry must be 16 bytes");

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

inline bool magic_matches(const char* bytes, const char (&magic)[8]) noexcept {
  return std::memcmp(bytes, magic, 8) == 0;
}

// True on x86-64 and every other little-endian host we build for. Checked once
// at startup because the on-disk format is defined little-endian.
bool host_is_little_endian() noexcept;

const char* section_kind_name(SectionKind kind) noexcept;

}  // namespace ivfpq
