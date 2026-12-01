#pragma once
#include "graticule/index.hpp"

namespace graticule {
class VectorSegment {
public:
    VectorSegment(const fs::path&, unsigned dim);
    ~VectorSegment();
    VectorSegment(const VectorSegment&) = delete;
    Vector row(Id) const;
    bool contains(Id) const;

private:
    std::vector<Id> ids_;
    int fd_;
    unsigned dim_;
    std::size_t offset_;
};
void save_segment(const fs::path&, unsigned dim, const Samples&);
void save_private(const fs::path&, const Atlas&, const Index&, std::size_t capacity,
                  double theta, std::uint64_t seed);
Index load_private(const fs::path&, const Atlas&);
}
