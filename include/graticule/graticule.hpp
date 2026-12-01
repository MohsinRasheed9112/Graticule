#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace graticule {
using Vector = std::vector<float>;
using Id = std::uint64_t;
namespace fs = std::filesystem;

enum class Kernel { scalar, native };
float dot(std::span<const float>, std::span<const float>, Kernel = Kernel::native);
Vector unit(Vector, Kernel = Kernel::native);
std::uint16_t half(float);
float unhalf(std::uint16_t);

struct Prefix {
    std::uint64_t bits{};
    unsigned length{};
    static Prefix of(std::uint64_t address, unsigned length);
    bool contains(std::uint64_t address) const;
    auto operator<=>(const Prefix&) const = default;
};

struct Axis {
    Vector basis;
    float lower{}, upper{}, median{}, left{}, right{};
    std::uint64_t split(float coordinate, unsigned bits) const;
    std::pair<float,float> interval(std::uint64_t bits, unsigned depth) const;
};
struct Leaf { std::vector<Axis> axes; double residual_sq{}, projected_sq{}; };
struct Probe {
    std::size_t width{}, candidates{}, expansion_cap{};
    Vector center, scale, weights, bias, output;
    float intercept{}, outside{};
    std::vector<std::pair<float,float>> thresholds;
    float logit(std::span<const float>) const;
};
struct ReferenceCell { std::uint64_t count{}; double residual_sq{}; };
struct Atlas {
    unsigned dim{}, branch{}, depth{}, chart_bits{};
    std::uint64_t seed{}, reference_size{};
    std::string model, revision, preprocessing, reference_hash;
    std::vector<std::vector<Vector>> levels;
    std::vector<Leaf> leaves;
    std::map<Prefix,ReferenceCell> reference;
    std::vector<std::uint64_t> reference_addresses;
    Vector rotation;
    Probe probe;
    std::vector<std::pair<Vector,std::uint64_t>> conformance;
    unsigned tree_bits() const;
    unsigned step() const;
    unsigned next(unsigned length) const;
    unsigned end() const;
    std::uint64_t address(std::span<const float>, Kernel = Kernel::native) const;
    std::size_t leaf(std::uint64_t) const;
    Vector representative(Prefix) const;
    void save(const fs::path&) const;
    static Atlas load(const fs::path&);
};

struct CodeView {
    std::span<const std::uint8_t> signs;
    float norm{}, alignment{};
};
struct Code {
    std::vector<std::uint8_t> signs;
    float norm{}, alignment{};
    bool operator==(const Code&) const = default;
    CodeView view() const {return {signs,norm,alignment};}
};
struct Estimate { float score{}, error{}; };
Vector rotation(unsigned dimension, std::uint64_t seed);
Code encode(std::span<const float> x, std::span<const float> anchor,
            std::span<const float> rotation, Kernel = Kernel::native);
Estimate estimate(const Code&, std::span<const float> q, std::span<const float> anchor,
                  std::span<const float> rotation, float epsilon);
struct Entry {
    std::uint64_t address{}, sequence{};
    Id id{};
    Code code;
    bool deleted{};
};
struct Run {
    std::vector<Entry> entries;
    std::vector<std::pair<std::size_t,std::size_t>> footer;
    explicit Run(std::vector<Entry> entries, const Atlas&);
    std::span<const Entry> range(Prefix) const;
    void save(const fs::path&, unsigned dim) const;
    static Run load(const fs::path&, const Atlas&, bool map_codes = false);
    CodeView code(const Entry&) const;
private:
    struct CodeMapping;
    std::shared_ptr<const CodeMapping> mapped;
};
std::map<Id,const Entry*> newest(std::span<const Run>);
Run merge(std::span<const Run>, const Atlas&);
struct CountNode {
    std::size_t count{};
    std::vector<Prefix> children;
};
struct Cover {
    std::map<Prefix,CountNode> trie;
    std::vector<Prefix> cells;
};
Cover cover(std::vector<std::uint64_t> sorted_addresses, const Atlas&, std::size_t capacity);
void save_counts(const fs::path&,std::vector<std::uint64_t>);
std::vector<std::uint64_t> read_counts(const fs::path&);
std::map<Id,Vector> read_vectors(const fs::path&, unsigned dimension);
std::vector<Vector> read_matrix(const fs::path&);
void write_matrix(const fs::path&, const std::vector<Vector>&);
std::vector<Vector> spherical(std::span<const Vector> data, unsigned clusters,
                              unsigned iterations, std::uint64_t seed, bool production);
Atlas fit_atlas(std::span<const Vector> data, unsigned branch, unsigned depth,
                unsigned axes, unsigned chart_bits, std::uint64_t seed, bool production,
                bool random_axes = false);
double variance_share(const Leaf&, std::span<const Vector>, std::span<const float> anchor);
bool refine(std::size_t count, std::size_t cap, double collection_share, double reference_share, double theta);
double first_percentile(std::vector<double>);
std::vector<double> softmax(std::span<const float>);
std::vector<double> labels(std::span<const Id> truth, const std::vector<std::vector<Id>>& candidate_ids);
std::vector<double> monotone_thresholds(const std::vector<std::pair<double,double>>& points,
                                       std::span<const double> targets);
std::vector<Id> exact(std::span<const float>, const std::map<Id,Vector>&, std::size_t);
std::array<float,7> features(const Atlas&,const Cover&,Prefix,std::span<const float>,std::size_t);
std::vector<Prefix> candidates(const Atlas&,const Cover&,std::span<const float>,std::size_t);
std::pair<Vector,float> prepare_query(std::span<const float>,std::span<const float>);
Estimate score_code(CodeView,std::span<const float>,float,float,float);
using VectorLookup = std::function<std::span<const float>(Id)>;
struct SearchResult {
    std::vector<Id> ids, scanned_ids;
    std::size_t ranges{}, reranked{}, expansions{};
    double predicted_mass{};
};
SearchResult search(const Atlas&, std::span<const Run>, const Cover&, std::span<const float>,
                    const VectorLookup&, std::size_t k, std::size_t scan_budget,
                    std::optional<float> tau = std::nullopt, float epsilon = 1.9f,
                    const std::map<Id,const Entry*>* snapshot = nullptr);
inline SearchResult search(const Atlas& a,std::span<const Run> runs,const Cover& c,std::span<const float> q,
                           const std::map<Id,Vector>& vectors,std::size_t k,std::size_t budget,
                           std::optional<float> tau=std::nullopt,float epsilon=1.9f,
                           const std::map<Id,const Entry*>* snapshot=nullptr) {
    return search(a,runs,c,q,[&](Id id)->std::span<const float>{return vectors.at(id);},k,budget,tau,epsilon,snapshot);
}
std::map<Id,Vector> visible_vectors(std::span<const Run>, const std::map<Id,Vector>&);
std::size_t process_write_bytes();
}
