#include "ivfpq/search.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "ivfpq/io.h"

namespace ivfpq {
namespace {

uint32_t effective_nprobe(const ClusterSource& source, const SearchConfig& config) noexcept {
  return config.nprobe < source.nlist() ? config.nprobe : source.nlist();
}

// ---------------------------------------------------------------------------
// Scalar kernels: the Phase 2 arithmetic, unchanged. One accumulator per
// centroid / LUT entry / candidate, over the original row-major payload.
// ---------------------------------------------------------------------------

void centroid_scan_scalar(const float* query, const float* centroids, uint32_t nlist,
                          uint32_t dim, SearchWorkspace* workspace) noexcept {
  workspace->clusters.reset();
  for (uint32_t cluster = 0; cluster < nlist; ++cluster) {
    const float* centroid = centroids + static_cast<uint64_t>(cluster) * dim;
    float acc = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) {
      const float diff = query[d] - centroid[d];
      acc += diff * diff;
    }
    workspace->clusters.push(cluster, acc);
  }
  workspace->clusters.sort();
}

void build_lut_scalar(const float* query, const float* codebook, uint32_t m, uint32_t kpq,
                      uint32_t dsub, float* lut) noexcept {
  for (uint32_t j = 0; j < m; ++j) {
    const float* query_sub = query + static_cast<uint64_t>(j) * dsub;
    const float* codebook_sub = codebook + static_cast<uint64_t>(j) * kpq * dsub;
    float* row = lut + static_cast<uint64_t>(j) * kpq;
    for (uint32_t entry = 0; entry < kpq; ++entry) {
      const float* centroid = codebook_sub + static_cast<uint64_t>(entry) * dsub;
      float acc = 0.0f;
      for (uint32_t d = 0; d < dsub; ++d) {
        const float diff = query_sub[d] - centroid[d];
        acc += diff * diff;
      }
      row[entry] = acc;
    }
  }
}

void scan_block_scalar(const uint8_t* codes, const uint32_t* ids, uint32_t length,
                       const float* lut, uint32_t m, uint32_t kpq, TopK* topk) noexcept {
  for (uint32_t i = 0; i < length; ++i) {
    const uint8_t* code = codes + static_cast<uint64_t>(i) * m;
    float dist = 0.0f;
    for (uint32_t j = 0; j < m; ++j) {
      dist += lut[static_cast<uint64_t>(j) * kpq + code[j]];
    }
    topk->push(ids[i], dist);
  }
}

// ---------------------------------------------------------------------------
// AVX2 kernels. Every lane accumulates its own value over the same scalar
// sequence (d = 0..dim-1 / d = 0..dsub-1 / j = 0..m-1), so the result is
// bit-identical to the scalar kernels: vector width only adds independent
// accumulators, it never reassociates one accumulator.
// ---------------------------------------------------------------------------

#if defined(__AVX2__)

void centroid_scan_avx2(const float* query, const float* centroids_scan, uint32_t nlist,
                        uint32_t dim, SearchWorkspace* workspace) noexcept {
  float* dists = workspace->cluster_dists.get();
  uint32_t cluster = 0;
  for (; cluster + 8 <= nlist; cluster += 8) {
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t d = 0; d < dim; ++d) {
      const __m256 q = _mm256_set1_ps(query[d]);
      const __m256 c =
          _mm256_loadu_ps(centroids_scan + static_cast<uint64_t>(d) * nlist + cluster);
      const __m256 diff = _mm256_sub_ps(q, c);
      acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
    }
    _mm256_storeu_ps(dists + cluster, acc);
  }
  for (; cluster < nlist; ++cluster) {
    float acc = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) {
      const float diff = query[d] - centroids_scan[static_cast<uint64_t>(d) * nlist + cluster];
      acc += diff * diff;
    }
    dists[cluster] = acc;
  }
  workspace->clusters.reset();
  for (uint32_t c = 0; c < nlist; ++c) {
    workspace->clusters.push(c, dists[c]);
  }
  workspace->clusters.sort();
}

void build_lut_avx2(const float* query, const float* codebook_scan, uint32_t m,
                    uint32_t kpq, uint32_t dsub, float* lut) noexcept {
  for (uint32_t j = 0; j < m; ++j) {
    const float* query_sub = query + static_cast<uint64_t>(j) * dsub;
    const float* block = codebook_scan + static_cast<uint64_t>(j) * kpq * dsub;
    float* row = lut + static_cast<uint64_t>(j) * kpq;
    uint32_t entry = 0;
    for (; entry + 8 <= kpq; entry += 8) {
      __m256 acc = _mm256_setzero_ps();
      for (uint32_t d = 0; d < dsub; ++d) {
        const __m256 q = _mm256_set1_ps(query_sub[d]);
        const __m256 c =
            _mm256_loadu_ps(block + static_cast<uint64_t>(d) * kpq + entry);
        const __m256 diff = _mm256_sub_ps(q, c);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
      }
      _mm256_storeu_ps(row + entry, acc);
    }
    for (; entry < kpq; ++entry) {
      float acc = 0.0f;
      for (uint32_t d = 0; d < dsub; ++d) {
        const float diff = query_sub[d] - block[static_cast<uint64_t>(d) * kpq + entry];
        acc += diff * diff;
      }
      row[entry] = acc;
    }
  }
}

void scan_block_avx2(const uint8_t* codes, const uint32_t* ids, uint32_t length,
                     const float* lut, uint32_t m, uint32_t kpq, TopK* topk) noexcept {
  uint32_t i = 0;
  for (; i + 8 <= length; i += 8) {
    const uint8_t* block = codes + static_cast<uint64_t>(i) * m;
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t j = 0; j < m; ++j) {
      // The eight candidates' byte j, loaded safely (no read past the block:
      // every index below is inside the block's `length * m` bytes).
      const __m128i bytes = _mm_setr_epi8(
          static_cast<char>(block[j]), static_cast<char>(block[m + j]),
          static_cast<char>(block[2 * m + j]), static_cast<char>(block[3 * m + j]),
          static_cast<char>(block[4 * m + j]), static_cast<char>(block[5 * m + j]),
          static_cast<char>(block[6 * m + j]), static_cast<char>(block[7 * m + j]), 0, 0, 0, 0, 0,
          0, 0, 0);
      const __m256i indices = _mm256_cvtepu8_epi32(bytes);
      acc = _mm256_add_ps(
          acc, _mm256_i32gather_ps(lut + static_cast<uint64_t>(j) * kpq, indices, 4));
    }
    float dist[8];
    _mm256_storeu_ps(dist, acc);
    for (uint32_t t = 0; t < 8; ++t) {
      topk->push(ids[i + t], dist[t]);
    }
  }
  for (; i < length; ++i) {
    const uint8_t* code = codes + static_cast<uint64_t>(i) * m;
    float dist = 0.0f;
    for (uint32_t j = 0; j < m; ++j) {
      dist += lut[static_cast<uint64_t>(j) * kpq + code[j]];
    }
    topk->push(ids[i], dist);
  }
}

#endif  // __AVX2__

bool search_query_scalar(ClusterSource& source, const float* query,
                         const SearchConfig& config, SearchWorkspace* workspace, char* err,
                         size_t err_cap) noexcept {
  const uint32_t m = source.m();
  const uint32_t kpq = source.kpq();
  const uint32_t dsub = source.dsub();

  centroid_scan_scalar(query, source.centroids(), source.nlist(), source.dim(), workspace);
  build_lut_scalar(query, source.codebook(), m, kpq, dsub, workspace->lut.get());

  workspace->topk.reset();
  const uint32_t probes = effective_nprobe(source, config);
  for (uint32_t p = 0; p < probes; ++p) {
    const uint32_t cluster = workspace->clusters.data()[p].id;
    const uint8_t* codes = nullptr;
    const uint32_t* ids = nullptr;
    uint32_t length = 0;
    if (!source.cluster_block(cluster, workspace->lane, &codes, &ids, &length, err,
                              err_cap)) {
      return false;
    }
    scan_block_scalar(codes, ids, length, workspace->lut.get(), m, kpq, &workspace->topk);
  }
  workspace->topk.sort();
  return true;
}

bool search_query_avx2(ClusterSource& source, const float* query,
                       const SearchConfig& config, SearchWorkspace* workspace, char* err,
                       size_t err_cap) noexcept {
#if defined(__AVX2__)
  const uint32_t m = source.m();
  const uint32_t kpq = source.kpq();
  const uint32_t dsub = source.dsub();

  centroid_scan_avx2(query, source.centroids_scan(), source.nlist(), source.dim(), workspace);
  build_lut_avx2(query, source.codebook_scan(), m, kpq, dsub, workspace->lut.get());

  workspace->topk.reset();
  const uint32_t probes = effective_nprobe(source, config);
  for (uint32_t p = 0; p < probes; ++p) {
    const uint32_t cluster = workspace->clusters.data()[p].id;
    const uint8_t* codes = nullptr;
    const uint32_t* ids = nullptr;
    uint32_t length = 0;
    if (!source.cluster_block(cluster, workspace->lane, &codes, &ids, &length, err,
                              err_cap)) {
      return false;
    }
    scan_block_avx2(codes, ids, length, workspace->lut.get(), m, kpq, &workspace->topk);
  }
  workspace->topk.sort();
  return true;
#else
  (void)source;
  (void)query;
  (void)config;
  (void)workspace;
  set_error(err, err_cap, "this build has no AVX2 kernel (compile with -mavx2)");
  return false;
#endif
}

}  // namespace

bool prepare_search(const ClusterSource& source, const SearchConfig& config,
                    SearchWorkspace* workspace, char* err, size_t err_cap) noexcept {
  // The depth is the workspace's own capacity: the CLI parsers cap the
  // benchmark at kMaxTopK, and a deeper caller states its depth by allocating a
  // deeper top-k set.
  if (config.k == 0) {
    set_error(err, err_cap, "--k must be >= 1");
    return false;
  }
  const uint32_t probes = effective_nprobe(source, config);
  if (probes == 0) {
    set_error(err, err_cap, "--nprobe must be >= 1");
    return false;
  }
  if (workspace->topk.k() != config.k) {
    set_error(err, err_cap, "cannot allocate a %u-entry top-k set", config.k);
    return false;
  }
  if (workspace->clusters.k() != probes) {
    set_error(err, err_cap, "the cluster set holds %u entries, expected %u",
              workspace->clusters.k(), probes);
    return false;
  }
  workspace->lut = alloc_aligned<float>(
      static_cast<size_t>(source.m()) * source.kpq());
  workspace->cluster_dists = alloc_aligned<float>(source.nlist());
  if (!workspace->lut || !workspace->cluster_dists) {
    set_error(err, err_cap, "cannot allocate the %u x %u LUT and %u centroid accumulators",
              source.m(), source.kpq(), source.nlist());
    return false;
  }
  return true;
}

bool search_query_adc(ClusterSource& source, const float* query, const SearchConfig& config,
                      Kernel kernel, SearchWorkspace* workspace, char* err,
                      size_t err_cap) noexcept {
  if (kernel == Kernel::kScalar) {
    return search_query_scalar(source, query, config, workspace, err, err_cap);
  }
  return search_query_avx2(source, query, config, workspace, err, err_cap);
}

uint64_t probed_vectors(const ClusterSource& source, const SearchWorkspace& workspace) noexcept {
  uint64_t total = 0;
  for (uint32_t p = 0; p < workspace.clusters.size(); ++p) {
    total += source.cluster_length(workspace.clusters.data()[p].id);
  }
  return total;
}

}  // namespace ivfpq
