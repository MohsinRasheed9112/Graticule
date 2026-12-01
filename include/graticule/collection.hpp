#pragma once
#include "graticule/index.hpp"

namespace graticule {

struct Mutation {
    Id id;
    std::optional<Vector> vector;
};

enum class CommitPoint { staged, published };
using CommitObserver = std::function<void(CommitPoint)>;

struct CommitResult {
    std::uint64_t generation{};
    std::uintmax_t private_bytes{};
    double private_share{};
};

class CollectionSnapshot {
public:
    static CollectionSnapshot open(const fs::path&, const Atlas&, std::string_view atlas_hash);
    std::uint64_t generation() const;
    std::uint64_t private_version() const;
    const std::map<Id,const Entry*>& latest() const;
    Vector vector(Id) const;
    Cover layout(const Atlas&, std::size_t capacity) const;
    SearchResult query(const Atlas&, const Cover&, std::span<const float>, std::size_t k,
                       std::size_t budget, std::optional<float> tau, float epsilon) const;
    SearchResult query_private(const Atlas&, std::span<const float>, std::size_t k,
                               std::size_t budget, std::size_t nprobe, float epsilon) const;

private:
    struct State;
    explicit CollectionSnapshot(std::shared_ptr<const State> state): state_(std::move(state)) {}
    std::shared_ptr<const State> state_;
};

CommitResult create_collection(const fs::path&, const Atlas&, std::string_view atlas_hash,
                               const Samples&, const CommitObserver& = {});
CommitResult mutate_collection(const fs::path&, const Atlas&, std::string_view atlas_hash,
                               const std::vector<Mutation>&, const CommitObserver& = {});
CommitResult compact_collection(const fs::path&, const Atlas&, std::string_view atlas_hash,
                                const CommitObserver& = {});
CommitResult refine_collection(const fs::path&, const Atlas&, std::string_view atlas_hash,
                               std::size_t capacity, double theta, std::uint64_t seed, bool production,
                               const CommitObserver& = {});
std::size_t recover_collection(const fs::path&, const Atlas&, std::string_view atlas_hash);

}
