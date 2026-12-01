#pragma once
#include "graticule/graticule.hpp"
#include <functional>
#include <memory>

namespace graticule {
struct Cell {
    Vector centroid, anchor;
    std::vector<Entry> postings;
    std::optional<std::pair<std::size_t,std::size_t>> private_cell;
};
struct Index {
    std::vector<Cell> cells;
    std::vector<Vector> public_anchors;
    unsigned anchor_bits{};
    std::size_t assigned{};
    double private_share{};
};
using Samples = std::vector<std::pair<Id,Vector>>;
Index partition(std::string_view method,const Atlas&,const Samples&,std::size_t capacity,
                std::size_t cells,std::uint64_t seed,double theta,bool production,
                const Samples* training_data=nullptr);
SearchResult scan(std::span<const Index>,std::span<const float> q,
                  std::span<const float> rotation,const VectorLookup&,std::size_t k,
                  std::size_t vector_budget,std::size_t nprobe,float epsilon,
                  std::size_t second_nprobe=0,std::span<const Run> shared_runs={},
                  const std::function<CodeView(Id)>& public_code={});
Index read_partition(const fs::path&,const Atlas&,const Samples&);
Samples load_samples(const fs::path&,Id offset,bool prepared=false);
std::vector<Run> make_runs(const Atlas&,const Samples&,std::size_t n,
                           std::uint64_t seed,Kernel kernel=Kernel::native);
std::vector<std::uint64_t> live_addresses(std::span<const Run>);
double recall(std::span<const Id> found,std::span<const Id> truth);
}
