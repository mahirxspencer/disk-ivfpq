// Header inspection, validation and writing for sectioned containers
// (`train.ivfpq`, `index.ivfpq`). The packer writes indexes through
// `write_container`; the loaders read them back through `load_container_header`
// and the validators below. Nothing here parses JSON: shapes carry the
// parameters, and the JSON `params` blob is opaque text.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ivfpq/dataset.h"
#include "ivfpq/format.h"

namespace ivfpq {

struct ContainerView {
  ContainerHeader header{};
  SectionDesc sections[kMaxSections]{};

  const SectionDesc* find(const char* name) const noexcept;
};

// Reads the 4096-byte header page (header + section table) and validates every
// field against the file size. Payload bytes are not read.
bool load_container_header(const char* path, ContainerView* out, char* err, size_t err_cap) noexcept;

// The container's one page rounding: every payload section starts on a page,
// and the packer and both disk paths must agree on it.
uint64_t align_up_page(uint64_t value) noexcept;

// True when the section's declared shape matches `kind`'s element size. Shapes
// are checked by division: untrusted counts are never multiplied.
bool section_shape_matches_kind(const SectionDesc& section) noexcept;

// Parameters derived from a train bundle's own sections (no vector set needed).
struct TrainBundleInfo {
  uint64_t ntotal = 0;
  uint32_t dim = 0;
  uint64_t nlist = 0;
  uint64_t m = 0;
  uint64_t kpq = 0;
  uint64_t dsub = 0;
};

// Rejects a non-finite value in an already loaded float array.
bool check_finite_values(const char* path, const char* section, const float* values,
                         uint64_t count, char* err, size_t err_cap) noexcept;

// The per-element subscript rules, shared by the chunked validator and the
// in-memory one so a violation is reported with one message, not two.
bool check_assignment(const char* path, uint64_t index, uint32_t cluster, uint64_t nlist,
                      char* err, size_t err_cap) noexcept;
bool check_code(const char* path, uint64_t index, uint32_t code, uint64_t kpq, uint64_t m,
                char* err, size_t err_cap) noexcept;

// The per-block value rules, used by the resident loader and the Phase 3 disk
// reader: every code below kpq, every id below ntotal and ascending inside
// the block. One owner, so a block the resident path rejects cannot be
// accepted from the cache.
bool validate_cluster_block(const char* path, uint32_t cluster, const uint8_t* codes,
                            const uint32_t* ids, uint32_t length, uint32_t kpq,
                            uint32_t m, uint64_t ntotal, char* err,
                            size_t err_cap) noexcept;

// Derives and checks a train bundle's structure and shapes without reading a
// payload: container kind 0, the four sections, dim/m/dsub/kpq/nlist bounds.
// The packer validates the structure before it reads or allocates anything.
bool derive_train_bundle(const char* path, const ContainerView& view, TrainBundleInfo* out,
                         char* err, size_t err_cap) noexcept;

// Value checks on arrays already loaded: every assignment a valid IVF cluster
// and every code byte a valid PQ centroid index. The packer runs this after a
// single read instead of scanning the file twice.
bool validate_train_values(const char* path, const TrainBundleInfo& info,
                           const uint32_t* assignments, const uint8_t* codes, char* err,
                           size_t err_cap) noexcept;

// Structure plus chunked value checks, keeping no payload: for the tool's
// `--train` validation, which has no reason to hold the bundle in memory.
bool validate_train_bundle_internal(const char* path, const ContainerView& view,
                                    TrainBundleInfo* out, char* err, size_t err_cap) noexcept;

// Validates a train bundle against the vector set it was trained on, including
// the *values* that later phases use as subscripts. A structurally valid but
// poisoned bundle (for example one with an assignment of 0xFFFFFFFF) is rejected
// here instead of producing out-of-bounds reads in the packer.
bool validate_train_bundle(const char* path, const ContainerView& view, const VectorSet& vectors,
                           char* err, size_t err_cap) noexcept;

// One section to write. `payload` is copied verbatim; `rows`/`cols` are the
// logical shape (0/0 for text).
struct SectionInput {
  const char* name = nullptr;
  SectionKind kind = SectionKind::kText;
  uint64_t rows = 0;
  uint64_t cols = 0;
  const void* payload = nullptr;
  uint64_t bytes = 0;
};

// Writes a complete container: header page, section table, then each payload
// page-aligned. Section payloads are written in the order given, so the caller
// controls the file's block layout. On failure the partial file is removed.
bool write_container(const char* path, ContainerKind kind, const SectionInput* sections,
                     uint32_t count, char* err, size_t err_cap) noexcept;

}  // namespace ivfpq
