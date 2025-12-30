#include <torch/extension.h>
#include <vector>

// Farthest point sampling (CPU implementation)
at::Tensor farthest_point_sample_cpu(const at::Tensor& xyz, int64_t npoint) {
    // xyz: [B, N, 3]
    AT_ASSERTM(xyz.dim() == 3, "xyz should be BxNx3");
    int64_t B = xyz.size(0);
    int64_t N = xyz.size(1);

    auto device = xyz.device();
    auto centroids = at::zeros({B, npoint}, at::device(device).dtype(at::kLong));
    auto distance = at::ones({B, N}, at::device(device)) * 1e10;

    // initial farthest: random index per batch
    auto farthest = (at::randint(0, N, {B}, at::device(device))).to(at::kLong);

    for (int64_t i = 0; i < npoint; ++i) {
        centroids.select(1, i) = farthest;

        // gather centroid coords: [B,3]
        auto batch_idx = at::arange(B, at::device(device)).to(at::kLong);
        auto centroid = xyz.index({batch_idx, farthest}); // [B,3]

        // compute squared distances
        auto diff = xyz - centroid.unsqueeze(1); // [B,N,3]
        auto dist = at::sum(diff * diff, /*dim=*/2); // [B,N]

        auto mask = dist < distance;
        distance = at::where(mask, dist, distance);

        // farthest = argmax(distance, dim=1)
        farthest = std::get<1>(distance.max(1));
    }

    // gather sampled xyz
    auto batch_idx = at::arange(B, at::device(device)).to(at::kLong).unsqueeze(1).repeat({1, npoint});
    auto sampled = xyz.index({batch_idx, centroids}); // [B,npoint,3]
    return sampled;
}

// Ball query: gather neighboring points within radius
std::vector<at::Tensor> ball_query_cpu(const at::Tensor& xyz, const at::Tensor& points,
                                      const at::Tensor& query_xyz, double radius, int64_t nsample) {
    // xyz: [B,N,3], points: [B,N,C], query_xyz: [B,npoint,3]
    AT_ASSERTM(xyz.dim() == 3, "xyz should be BxNx3");
    int64_t B = xyz.size(0);
    int64_t N = xyz.size(1);
    int64_t npoint = query_xyz.size(1);
    int64_t C = points.size(2);

    auto device = xyz.device();
    auto grouped_idx = at::zeros({B, npoint, nsample}, at::device(device).dtype(at::kLong));

    // compute pairwise distances per batch
    for (int64_t b = 0; b < B; ++b) {
        auto xyz_b = xyz[b]; // [N,3]
        auto query_b = query_xyz[b]; // [npoint,3]

        // compute distances: [npoint, N]
        auto diff = query_b.unsqueeze(1) - xyz_b.unsqueeze(0); // [npoint,N,3]
        auto dist = at::sum(diff * diff, /*dim=*/2); // [npoint,N]

        for (int64_t i = 0; i < npoint; ++i) {
            auto dist_i = dist.select(0, i);
            auto mask = dist_i <= radius * radius;
            auto valid_idx = at::nonzero(mask).squeeze(1);

            if (valid_idx.numel() == 0) {
                // fallback to nearest neighbor
                auto min_idx = std::get<1>(dist_i.min(0));
                grouped_idx[b][i].fill_(min_idx.item<long>());
            } else if (valid_idx.numel() <= nsample) {
                // fill with available and pad with first
                int64_t k = valid_idx.numel();
                for (int64_t j = 0; j < k; ++j) grouped_idx[b][i][j] = valid_idx[j].item<long>();
                for (int64_t j = k; j < nsample; ++j) grouped_idx[b][i][j] = valid_idx[0].item<long>();
            } else {
                // randomly sample nsample from valid_idx
                auto perm = at::randperm(valid_idx.numel(), at::device(device));
                for (int64_t j = 0; j < nsample; ++j) grouped_idx[b][i][j] = valid_idx[perm[j]].item<long>();
            }
        }
    }

    // gather grouped_xyz and grouped_points
    auto batch_idx = at::arange(B, at::device(device)).to(at::kLong).view({B, 1, 1}).repeat({1, npoint, nsample});
    auto grouped_xyz = xyz.index({batch_idx, grouped_idx}); // [B,npoint,nsample,3]
    auto grouped_points = points.index({batch_idx, grouped_idx}); // [B,npoint,nsample,C]

    // center coordinates
    grouped_xyz = grouped_xyz - query_xyz.unsqueeze(2);

    return {grouped_xyz, grouped_points};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("farthest_point_sample", &farthest_point_sample_cpu, "Farthest Point Sampling (CPU)");
    m.def("ball_query", &ball_query_cpu, "Ball Query (CPU)");
}
