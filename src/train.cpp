#include "ivfpq/train.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "ivfpq/io.h"

namespace ivfpq {
namespace {

// SplitMix64, seeded by `--seed`. k-means++ needs only `below(n)` and
// `unit()`, and a given seed must pick the same points on every host, so the
// state is one 64-bit word and the draws are exactly these; the oracle's
// numpy PCG64 stream is not reproduced across languages. The modulo bias is
// below 2^-32 for `n <= 2^32`, and the points it picks are reseeded
// deterministically, so the bias is documented here, not hidden.
struct Rng {
  uint64_t state = 0;

  uint64_t next() noexcept {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

  uint64_t below(uint64_t n) noexcept { return next() % n; }

  // Uniform in [0, 1) with 53 random bits, the usual double draw.
  double unit() noexcept { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

// The scans' metric: sequential FP32 sum over `d` of `(a[d] - b[d])^2`.
float squared_l2(const float* a, const float* b, uint32_t dim) noexcept {
  float acc = 0.0f;
  for (uint32_t d = 0; d < dim; ++d) {
    const float diff = a[d] - b[d];
    acc += diff * diff;
  }
  return acc;
}

// One row against every centroid: the first nearest index and its distance
// in one pass over the table.
struct Nearest {
  uint32_t index = 0;
  float d2 = 0.0f;
};

// First index on ties, exactly `argmin` over the sequential distances.
Nearest nearest_with_distance(const float* row, const float* table, uint32_t count,
                              uint32_t dim) noexcept {
  Nearest best;
  best.d2 = squared_l2(row, table, dim);
  for (uint32_t c = 1; c < count; ++c) {
    const float d2 = squared_l2(row, table + static_cast<uint64_t>(c) * dim, dim);
    if (d2 < best.d2) {
      best.index = c;
      best.d2 = d2;
    }
  }
  return best;
}

uint32_t nearest(const float* row, const float* table, uint32_t count, uint32_t dim) noexcept {
  return nearest_with_distance(row, table, count, dim).index;
}

// `alloc_aligned` rounds every allocation up to 64 bytes; the budget quotes
// the same rounding, so its byte count is what the run actually allocates.
constexpr uint64_t align_up_64(uint64_t bytes) noexcept {
  return (bytes + 63) / 64 * 64;
}

// The one k-means scratch layout: `workspace_init` carves exactly these
// views out of one allocation, and `training_bytes` budgets exactly this, so
// the two cannot drift apart. The empty-cluster order is separate because
// it is only allocated when a cluster empties.
uint64_t workspace_bytes(uint32_t k, uint32_t dim, uint64_t n) noexcept {
  uint64_t bytes = 0;
  bytes += align_up_64(static_cast<uint64_t>(k) * dim * sizeof(float));   // centers
  bytes += align_up_64(static_cast<uint64_t>(k) * dim * sizeof(float));   // updated
  bytes += align_up_64(n * sizeof(uint32_t));                             // labels
  bytes += align_up_64(n * sizeof(uint32_t));                             // next_labels
  bytes += align_up_64(n * sizeof(float));                                // min_d2
  bytes += align_up_64(static_cast<uint64_t>(k) * dim * sizeof(double));  // sums
  bytes += align_up_64(static_cast<uint64_t>(k) * sizeof(uint64_t));       // counts
  return bytes;
}

// One k-means run's scratch, carved from one allocation so the budget and
// the run share one description; every view starts 64-byte aligned inside
// the block.
struct Workspace {
  AlignedBuf<uint8_t> storage;
  float* centers = nullptr;        // k x dim
  float* updated = nullptr;        // k x dim
  uint32_t* labels = nullptr;      // n
  uint32_t* next_labels = nullptr;  // n
  float* min_d2 = nullptr;         // n
  double* sums = nullptr;          // k x dim
  uint64_t* counts = nullptr;      // k
  AlignedBuf<uint64_t> order;      // n, only when a cluster is empty
};

bool workspace_init(Workspace* work, uint32_t k, uint32_t dim, uint64_t n, char* err,
                    size_t err_cap) noexcept {
  const uint64_t bytes = workspace_bytes(k, dim, n);
  work->storage = alloc_aligned<uint8_t>(static_cast<size_t>(bytes));
  if (!work->storage) {
    set_error(err, err_cap,
              "cannot allocate the %llu-byte k-means workspace (%llu rows, %u centroids)",
              static_cast<unsigned long long>(bytes),
              static_cast<unsigned long long>(n), k);
    return false;
  }
  uint8_t* base = work->storage.get();
  uint64_t offset = 0;
  const auto carve = [base, &offset](uint64_t view_bytes) noexcept -> void* {
    uint8_t* view = base + offset;
    offset += align_up_64(view_bytes);
    return view;
  };
  work->centers = static_cast<float*>(carve(static_cast<uint64_t>(k) * dim * sizeof(float)));
  work->updated = static_cast<float*>(carve(static_cast<uint64_t>(k) * dim * sizeof(float)));
  work->labels = static_cast<uint32_t*>(carve(n * sizeof(uint32_t)));
  work->next_labels = static_cast<uint32_t*>(carve(n * sizeof(uint32_t)));
  work->min_d2 = static_cast<float*>(carve(n * sizeof(float)));
  work->sums = static_cast<double*>(carve(static_cast<uint64_t>(k) * dim * sizeof(double)));
  work->counts = static_cast<uint64_t*>(carve(static_cast<uint64_t>(k) * sizeof(uint64_t)));
  // Until this line the carve order and `workspace_bytes` are two lists; if a
  // future edit adds a view to one of them, the run refuses instead of
  // writing past the allocation.
  if (offset != bytes) {
    set_error(err, err_cap, "the workspace layout does not add up (%llu of %llu bytes)",
              static_cast<unsigned long long>(offset), static_cast<unsigned long long>(bytes));
    return false;
  }
  return true;
}

// The mean update from `labels`: counts and double-precision column sums in
// ascending row order, the mean for every non-empty cluster written to
// `updated`, and — when `reseed_empty` — farthest-point reseeding for the
// empty ones. `updated` starts as a copy of `centers`, so an empty cluster
// keeps its center when it is not reseeded (the final pass, like the
// oracle's).
bool mean_update(const float* rows, uint64_t n, uint32_t dim, uint32_t k,
                 const uint32_t* labels, const float* min_d2, const float* centers,
                 float* updated, double* sums, uint64_t* counts,
                 AlignedBuf<uint64_t>* order, bool reseed_empty, char* err,
                 size_t err_cap) noexcept {
  const uint64_t center_values = static_cast<uint64_t>(k) * dim;
  std::memset(counts, 0, static_cast<size_t>(k) * sizeof(uint64_t));
  std::memset(sums, 0, static_cast<size_t>(center_values) * sizeof(double));
  for (uint64_t i = 0; i < n; ++i) {
    const uint32_t label = labels[i];
    ++counts[label];
    double* sum = sums + static_cast<uint64_t>(label) * dim;
    const float* row = rows + i * dim;
    for (uint32_t d = 0; d < dim; ++d) {
      sum[d] += row[d];
    }
  }
  bool any_empty = false;
  std::memcpy(updated, centers, static_cast<size_t>(center_values) * sizeof(float));
  for (uint32_t c = 0; c < k; ++c) {
    if (counts[c] == 0) {
      any_empty = true;
      continue;
    }
    float* center = updated + static_cast<uint64_t>(c) * dim;
    const double* sum = sums + static_cast<uint64_t>(c) * dim;
    const double count = static_cast<double>(counts[c]);
    for (uint32_t d = 0; d < dim; ++d) {
      center[d] = static_cast<float>(sum[d] / count);
    }
  }
  if (reseed_empty && any_empty) {
    // Farthest rows first, ties by ascending row index: the oracle's stable
    // `argsort(-min_d2)`, so reseeding cannot depend on the sort's mood.
    if (!*order) {
      *order = alloc_aligned<uint64_t>(static_cast<size_t>(n));
      if (!*order) {
        set_error(err, err_cap, "cannot allocate the %llu-entry empty-cluster order",
                  static_cast<unsigned long long>(n));
        return false;
      }
    }
    uint64_t* sorted = order->get();
    for (uint64_t i = 0; i < n; ++i) {
      sorted[i] = i;
    }
    std::sort(sorted, sorted + n, [min_d2](uint64_t a, uint64_t b) noexcept {
      if (min_d2[a] != min_d2[b]) {
        return min_d2[a] > min_d2[b];
      }
      return a < b;
    });
    uint64_t next = 0;
    for (uint32_t c = 0; c < k; ++c) {
      if (counts[c] != 0) {
        continue;
      }
      std::memcpy(updated + static_cast<uint64_t>(c) * dim, rows + sorted[next++] * dim,
                  static_cast<size_t>(dim) * sizeof(float));
    }
  }
  return true;
}

// The oracle's k-means: k-means++ over `rows` (n x dim), up to `iterations`
// Lloyd passes with farthest-point reseeding of empty clusters, then one
// final assignment/mean pass whose output is the bundle. That last pass is
// what makes the tables re-derivable: every centroid is exactly the float64
// mean of the rows its assignment names (see the acceptance). `passes`
// counts the Lloyd passes (the final pass is not one), and `mean_objective`
// is the mean final squared-L2 to each row's assigned centroid.
bool kmeans(const float* rows, uint64_t n, uint32_t dim, uint32_t k, uint32_t iterations,
            uint64_t seed, float* centers, uint32_t* labels, uint64_t* passes,
            double* mean_objective, char* err, size_t err_cap) noexcept {
  if (k == 0 || k > n) {
    set_error(err, err_cap, "k-means needs 1..%llu centroids for %llu rows",
              static_cast<unsigned long long>(k), static_cast<unsigned long long>(n));
    return false;
  }
  const uint64_t center_values = static_cast<uint64_t>(k) * dim;
  Workspace work;
  if (!workspace_init(&work, k, dim, n, err, err_cap)) {
    return false;
  }

  Rng rng{seed};
  // --- k-means++ ----------------------------------------------------------
  {
    const uint64_t first = rng.below(n);
    std::memcpy(work.centers, rows + first * dim, static_cast<size_t>(dim) * sizeof(float));
    for (uint64_t i = 0; i < n; ++i) {
      work.min_d2[i] = squared_l2(rows + i * dim, work.centers, dim);
    }
    for (uint32_t j = 1; j < k; ++j) {
      double total = 0.0;
      for (uint64_t i = 0; i < n; ++i) {
        total += work.min_d2[i];
      }
      float* center = work.centers + static_cast<uint64_t>(j) * dim;
      if (!(total > 0.0) || !std::isfinite(total)) {
        const uint64_t pick = rng.below(n);
        std::memcpy(center, rows + pick * dim, static_cast<size_t>(dim) * sizeof(float));
        continue;
      }
      // The first row whose cumulative weight reaches the draw, the same
      // selection `np.searchsorted` makes on the cumulative sums.
      const double target = rng.unit() * total;
      double acc = 0.0;
      uint64_t pick = n - 1;
      for (uint64_t i = 0; i < n; ++i) {
        acc += work.min_d2[i];
        if (acc >= target) {
          pick = i;
          break;
        }
      }
      std::memcpy(center, rows + pick * dim, static_cast<size_t>(dim) * sizeof(float));
      for (uint64_t i = 0; i < n; ++i) {
        const float d2 = squared_l2(rows + i * dim, center, dim);
        if (d2 < work.min_d2[i]) {
          work.min_d2[i] = d2;
        }
      }
    }
  }

  // --- Lloyd passes -------------------------------------------------------
  bool first_pass = true;
  uint64_t made = 0;
  for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
    for (uint64_t i = 0; i < n; ++i) {
      const Nearest best = nearest_with_distance(rows + i * dim, work.centers, k, dim);
      work.next_labels[i] = best.index;
      work.min_d2[i] = best.d2;
    }
    const bool changed = first_pass || std::memcmp(work.next_labels, work.labels,
                                                  static_cast<size_t>(n) * sizeof(uint32_t)) != 0;
    if (!mean_update(rows, n, dim, k, work.next_labels, work.min_d2, work.centers,
                     work.updated, work.sums, work.counts, &work.order, true, err,
                     err_cap)) {
      return false;
    }
    // memcmp also reads -0.0 and +0.0 as a move where numpy's `==` would
    // not; that can only cost one extra pass, never a wrong table.
    const bool moved = std::memcmp(work.updated, work.centers,
                                   static_cast<size_t>(center_values) * sizeof(float)) != 0;
    std::memcpy(work.centers, work.updated, static_cast<size_t>(center_values) * sizeof(float));
    std::memcpy(work.labels, work.next_labels, static_cast<size_t>(n) * sizeof(uint32_t));
    ++made;
    first_pass = false;
    if (!changed && !moved) {
      break;
    }
  }

  // --- the final assignment and mean pass the bundle is built from --------
  for (uint64_t i = 0; i < n; ++i) {
    const Nearest best = nearest_with_distance(rows + i * dim, work.centers, k, dim);
    work.labels[i] = best.index;
    work.min_d2[i] = best.d2;
  }
  if (!mean_update(rows, n, dim, k, work.labels, work.min_d2, work.centers, work.updated,
                   work.sums, work.counts, &work.order, false, err, err_cap)) {
    return false;
  }
  std::memcpy(centers, work.updated, static_cast<size_t>(center_values) * sizeof(float));
  double total = 0.0;
  for (uint64_t i = 0; i < n; ++i) {
    total += work.min_d2[i];
  }
  *mean_objective = total / static_cast<double>(n);
  *passes = made;
  std::memcpy(labels, work.labels, static_cast<size_t>(n) * sizeof(uint32_t));
  return true;
}

}  // namespace

uint64_t training_bytes(uint64_t ntotal, uint32_t dim, uint32_t nlist, uint32_t m,
                        uint32_t kpq) noexcept {
  const uint64_t dsub = m == 0 ? 0 : dim / m;
  uint64_t bytes = 0;
  // The four output tables and the subspace copy/PQ labels held across the
  // PQ loop, each 64-byte rounded like `alloc_aligned`.
  bytes += align_up_64(static_cast<uint64_t>(nlist) * dim * sizeof(float));   // centroids
  bytes += align_up_64(ntotal * sizeof(uint32_t));                            // assignments
  bytes += align_up_64(static_cast<uint64_t>(m) * kpq * dsub * sizeof(float));  // codebook
  bytes += align_up_64(ntotal * m);                                           // codes
  bytes += align_up_64(ntotal * dsub * sizeof(float));                        // subspace copy
  bytes += align_up_64(ntotal * sizeof(uint32_t));                            // PQ labels
  // The IVF and PQ runs do not overlap, so only the larger scratch counts,
  // and the empty-cluster order is allocated once at most.
  const uint64_t ivf_scratch = workspace_bytes(nlist, dim, ntotal);
  const uint64_t pq_scratch = workspace_bytes(kpq, static_cast<uint32_t>(dsub), ntotal);
  bytes += ivf_scratch > pq_scratch ? ivf_scratch : pq_scratch;
  bytes += align_up_64(ntotal * sizeof(uint64_t));  // empty-cluster order
  return bytes;
}

bool train_tables(const VectorSet& vectors, const TrainConfig& config, TrainResult* out,
                  char* err, size_t err_cap) noexcept {
  *out = TrainResult{};
  if (config.nlist == 0 || config.nlist > kMaxTrainNlist) {
    set_error(err, err_cap, "--nlist must be in 1..%u", kMaxTrainNlist);
    return false;
  }
  if (config.nlist > vectors.ntotal) {
    set_error(err, err_cap, "--nlist %u exceeds the corpus size %llu", config.nlist,
              static_cast<unsigned long long>(vectors.ntotal));
    return false;
  }
  if (config.m == 0 || config.m > kMaxTrainSubspaces) {
    set_error(err, err_cap, "--m must be in 1..%u", kMaxTrainSubspaces);
    return false;
  }
  if (config.m > vectors.dim || vectors.dim % config.m != 0) {
    set_error(err, err_cap, "--m %u does not divide the corpus dim %u", config.m, vectors.dim);
    return false;
  }
  if (config.kpq == 0 || config.kpq > 256) {
    set_error(err, err_cap, "--kpq must be in 1..256 (codes are one byte per subspace)");
    return false;
  }
  if (config.kpq > vectors.ntotal) {
    set_error(err, err_cap, "--kpq %u exceeds the corpus size %llu", config.kpq,
              static_cast<unsigned long long>(vectors.ntotal));
    return false;
  }
  if (config.iterations == 0 || config.iterations > kMaxTrainIterations) {
    set_error(err, err_cap, "--iterations must be in 1..%u", kMaxTrainIterations);
    return false;
  }
  if (config.pq_iterations == 0 || config.pq_iterations > kMaxTrainIterations) {
    set_error(err, err_cap, "--pq-iterations must be in 1..%u", kMaxTrainIterations);
    return false;
  }

  const uint64_t n = vectors.ntotal;
  const uint32_t dim = vectors.dim;
  const uint32_t m = config.m;
  const uint32_t kpq = config.kpq;
  const uint32_t dsub = dim / m;
  out->centroids =
      alloc_aligned<float>(static_cast<size_t>(static_cast<uint64_t>(config.nlist) * dim));
  out->assignments = alloc_aligned<uint32_t>(static_cast<size_t>(n));
  out->codebook = alloc_aligned<float>(
      static_cast<size_t>(static_cast<uint64_t>(m) * kpq * dsub));
  out->codes = alloc_aligned<uint8_t>(static_cast<size_t>(n * m));
  if (!out->centroids || !out->assignments || !out->codebook || !out->codes) {
    set_error(err, err_cap, "cannot allocate the trained tables (%llu vectors, %u dim)",
              static_cast<unsigned long long>(n), dim);
    return false;
  }

  uint64_t ivf_passes = 0;
  double objective = 0.0;
  if (!kmeans(vectors.data.get(), n, dim, config.nlist, config.iterations, config.seed,
              out->centroids.get(), out->assignments.get(), &ivf_passes, &objective, err,
              err_cap)) {
    return false;
  }

  // The PQ codebook: one k-means per subspace over that subspace's raw
  // coordinates, seeded like the oracle (`seed + 101 * (j + 1)`).
  AlignedBuf<float> sub = alloc_aligned<float>(static_cast<size_t>(n * dsub));
  AlignedBuf<uint32_t> pq_labels = alloc_aligned<uint32_t>(static_cast<size_t>(n));
  if (!sub || !pq_labels) {
    set_error(err, err_cap, "cannot allocate the %llu x %u subspace copy",
              static_cast<unsigned long long>(n), dsub);
    return false;
  }
  uint64_t pq_passes = 0;
  double pq_objective = 0.0;
  for (uint32_t j = 0; j < m; ++j) {
    const uint32_t start = j * dsub;
    for (uint64_t i = 0; i < n; ++i) {
      std::memcpy(sub.get() + i * dsub, vectors.data.get() + i * dim + start,
                  static_cast<size_t>(dsub) * sizeof(float));
    }
    float* centers = out->codebook.get() + static_cast<uint64_t>(j) * kpq * dsub;
    uint64_t passes = 0;
    double subspace_objective = 0.0;
    if (!kmeans(sub.get(), n, dsub, kpq, config.pq_iterations,
                config.seed + 101 * (static_cast<uint64_t>(j) + 1), centers,
                pq_labels.get(), &passes, &subspace_objective, err, err_cap)) {
      return false;
    }
    pq_passes += passes;
    pq_objective += subspace_objective;
  }

  // The codes: the per-subspace nearest codebook entry, the same rule the
  // encoder documents, so numpy can re-derive every byte.
  for (uint64_t i = 0; i < n; ++i) {
    const float* row = vectors.data.get() + i * dim;
    for (uint32_t j = 0; j < m; ++j) {
      const uint32_t code = nearest(row + static_cast<uint64_t>(j) * dsub,
                                    out->codebook.get() + static_cast<uint64_t>(j) * kpq * dsub,
                                    kpq, dsub);
      out->codes.get()[i * m + j] = static_cast<uint8_t>(code);
    }
  }

  out->ntotal = n;
  out->dim = dim;
  out->nlist = config.nlist;
  out->m = m;
  out->kpq = kpq;
  out->dsub = dsub;
  out->ivf_passes = ivf_passes;
  out->pq_passes = pq_passes;
  out->ivf_objective = objective;
  out->pq_objective = pq_objective / static_cast<double>(m);
  return true;
}

}  // namespace ivfpq
