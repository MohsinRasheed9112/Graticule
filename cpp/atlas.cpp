#include "graticule/graticule.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#ifdef GRATICULE_FAISS
#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#endif

namespace graticule {
namespace {
std::size_t nearest(std::span<const float> x,std::span<const Vector> centroids,
                    Kernel kernel=Kernel::native) {
    if (centroids.empty()) throw std::invalid_argument("empty centroid set");
    std::size_t best=0;
    float score=-std::numeric_limits<float>::infinity();
    for (std::size_t i=0;i<centroids.size();++i) {
        float candidate=dot(x,centroids[i],kernel);
        if (candidate>score) {score=candidate;best=i;}
    }
    return best;
}
Vector residual(std::span<const float> x,std::span<const float> anchor) {
    Vector r(x.size());
    for (std::size_t i=0;i<x.size();++i) r[i]=x[i]-anchor[i];
    return r;
}
unsigned centroid_index(Prefix c,unsigned level_bits) {
    return level_bits?unsigned(c.bits>>(64-level_bits)):0;
}
float median(std::span<const float> values,float fallback) {
    if (values.empty()) return fallback;
    auto j=values.size()/2;
    return values.size()%2?values[j]:values[j-1]+(values[j]-values[j-1])*0.5f;
}
void orthogonalize(Vector& x,std::span<const Axis> prev) {
    for (const auto& a:prev) {
        auto weight=dot(x,a.basis);
        for (std::size_t j=0;j<x.size();++j) x[j]-=weight*a.basis[j];
    }
}
Vector weighted_axes(std::span<const Vector> centered,const Vector& x) {
    Vector output(x.size(),0);
    for (const auto& v:centered) {
        auto weight=dot(v,x);
        for (std::size_t j=0;j<x.size();++j) output[j]+=weight*v[j];
    }
    return output;
}
std::vector<Vector> tour(std::vector<Vector> centroids,const Vector* previous) {
    std::vector<Vector> output;
    output.reserve(centroids.size());
    while (!centroids.empty()) {
        auto i=previous?nearest(*previous,centroids):0;
        output.push_back(std::move(centroids[i]));
        centroids.erase(centroids.begin()+i);
        previous=&output.back();
    }
    bool improved=true;
    while (improved) {
        improved=false;
        for (std::size_t i=1;i+1<output.size();++i)
            for (std::size_t j=i+1;j<output.size();++j) {
                float old=dot(output[i-1],output[i]),new_score=dot(output[i-1],output[j]);
                if (j+1<output.size()) {
                    old+=dot(output[j],output[j+1]); new_score+=dot(output[i],output[j+1]);
                }
                if (new_score>old+1e-6f) {
                    std::reverse(output.begin()+i,output.begin()+j+1);
                    improved=true;
                }
            }
    }
    return output;
}
}
unsigned Atlas::step() const { return std::countr_zero(branch); }
unsigned Atlas::tree_bits() const {return depth*step();}
unsigned Atlas::end() const {return tree_bits()+chart_bits;}
unsigned Atlas::next(unsigned length) const {return length<tree_bits()?length+step():length+1;}
std::size_t Atlas::leaf(std::uint64_t a) const {
    return tree_bits()?a>>(64-tree_bits()):0;
}
std::uint64_t Atlas::address(std::span<const float> x,Kernel kernel) const {
    if (x.size()!=dim) throw std::invalid_argument("address dimensions");
    std::size_t index=0;
    for (const auto& level:levels)
        index=index*branch+nearest(x,std::span(level).subspan(index*branch,branch),kernel);
    std::uint64_t output=index;
    if (chart_bits) {
        const auto& l=leaves.at(index);
        const Vector r=residual(x,levels.back().at(index));
        const unsigned p=static_cast<unsigned>(l.axes.size());
        std::vector<std::uint64_t> coordinates(p);
        for (unsigned axis=0;axis<p;++axis) {
            unsigned bits=chart_bits/p+(axis<chart_bits%p);
            coordinates[axis]=l.axes[axis].split(dot(r,l.axes[axis].basis,kernel),bits);
        }
        for (unsigned bit=0;bit<chart_bits;++bit) {
            const unsigned axis=bit%p, total=chart_bits/p+(axis<chart_bits%p);
            output=(output<<1)|((coordinates[axis]>>(total-1-bit/p))&1);
        }
    }
    return output<<(64-end());
}
Vector Atlas::representative(Prefix c) const {
    if (!c.length) return Vector(dim);
    auto tree=std::min(c.length,tree_bits());
    if (tree%step()) throw std::invalid_argument("not a tree-level prefix");
    auto ix=centroid_index(c,tree);
    Vector result=levels.at(tree/step()-1).at(ix);
    if (c.length<=tree) return result;
    const auto& axes=leaves.at(ix).axes;
    auto p=axes.size();
    std::vector<std::uint64_t> sub(p);
    std::vector<unsigned> widths(p);
    for (unsigned b=0;b<c.length-tree;++b) {
        auto axis=b%p;
        sub[axis]=(sub[axis]<<1)|((c.bits>>(63-tree-b))&1);
        ++widths[axis];
    }
    for (std::size_t a=0;a<p;++a) {
        const auto [lo,hi]=axes[a].interval(sub[a],widths[a]);
        auto m=lo+(hi-lo)*0.5f;
        for (unsigned j=0;j<dim;++j) result[j]+=m*axes[a].basis[j];
    }
    return result;
}
std::vector<Vector> spherical(std::span<const Vector> data,unsigned k,unsigned iterations,
                              std::uint64_t seed,bool production) {
    if (data.empty() || !k) throw std::invalid_argument("k-means needs data and clusters");
    const auto d=data.front().size();
    unsigned fit=std::min<std::size_t>(k,data.size());
    std::vector<Vector> centroids;
#ifdef GRATICULE_FAISS
    if (production && fit>1) {
        std::vector<float> flat;
        flat.reserve(data.size()*d);
        for (const auto& x:data) flat.insert(flat.end(),x.begin(),x.end());
        faiss::ClusteringParameters parameters;
        parameters.spherical=true;
        parameters.niter=int(iterations);
        parameters.seed=int(seed&0x7fffffff);
        parameters.min_points_per_centroid=1;
        const auto all_per_centroid=(data.size()+fit-1)/fit;
        if (all_per_centroid*fit>std::size_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("full training set exceeds the Faiss clustering parameter range");
        parameters.max_points_per_centroid=int(all_per_centroid);
        faiss::Clustering clustering(int(d),int(fit),parameters);
        faiss::IndexFlatIP index(d);
        clustering.train(data.size(),flat.data(),index);
        for (unsigned i=0;i<fit;++i) {
            auto pos=clustering.centroids.begin()+i*d;
            centroids.emplace_back(pos,pos+d);
        }
    }
#else
    if (production) throw std::runtime_error("production atlas requires the pinned Faiss build");
#endif
    if (centroids.empty()) {
        std::mt19937_64 rng(seed);
        std::vector<std::size_t> order(data.size());
        std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin(),order.end(),rng);
        for (unsigned i=0;i<fit;++i) centroids.push_back(data[order[i]]);
        for (unsigned i=0;i<iterations;++i) {
            std::vector<Vector> sums(fit,Vector(d));
            for (const auto& x:data) {
                auto& sum=sums[nearest(x,centroids)];
                for (std::size_t j=0;j<d;++j) sum[j]+=x[j];
            }
            for (unsigned c=0;c<fit;++c)
                if (dot(sums[c],sums[c])>0) centroids[c]=unit(std::move(sums[c]));
        }
    }
    while (centroids.size()<k) centroids.push_back(centroids.back());
    return centroids;
}
Atlas fit_atlas(std::span<const Vector> input,unsigned branch,unsigned depth,unsigned p,
                unsigned bits,std::uint64_t seed,bool production,bool random_axes) {
    if (input.empty()||branch<2||!std::has_single_bit(branch)||!depth||
        depth*std::countr_zero(branch)+bits>64||(!p&&bits)||p>input.front().size())
        throw std::invalid_argument("invalid atlas geometry");
    Atlas a;
    a.dim=input.front().size();a.branch=branch;a.depth=depth;a.chart_bits=bits;
    a.seed=seed;a.reference_size=input.size();a.rotation=rotation(a.dim,seed);
    for (const auto& x:input) if (x.size()!=a.dim) throw std::invalid_argument("ragged atlas input");
    std::vector<std::vector<std::size_t>> groups(1);
    groups.front().resize(input.size());
    std::iota(groups.front().begin(),groups.front().end(),0);
    for (unsigned level=0;level<depth;++level) {
        std::vector<Vector> centroids;
        std::vector<std::vector<std::size_t>> assigned(groups.size()*branch);
        for (std::size_t g=0;g<groups.size();++g) {
            std::vector<Vector> subset;
            for (auto i:groups[g]) subset.push_back(input[i]);
            const auto previous=(g%branch!=0)?&centroids.back():nullptr;
            std::vector<Vector> kids;
            if (subset.empty()) kids.assign(branch,a.levels.back()[g]);
            else kids=spherical(subset,branch,25,seed+g+level*0x10000ULL,production);
            if (depth!=1 || bits!=0) kids=tour(std::move(kids),previous);
            for (auto& c:kids) for (float& z:c) z=unhalf(half(z));
            for (auto i:groups[g]) assigned[g*branch+nearest(input[i],kids)].push_back(i);
            for (auto& c:kids) centroids.push_back(std::move(c));
        }
        a.levels.push_back(std::move(centroids));
        groups=std::move(assigned);
    }
    a.leaves.resize(groups.size());
    for (std::size_t g=0;g<groups.size();++g) {
        auto& leaf=a.leaves[g];
        const auto& anchor=a.levels.back()[g];
        std::vector<Vector> rs,centered;
        Vector mean(a.dim);
        for (auto i:groups[g]) {
            rs.push_back(residual(input[i],anchor));
            for (unsigned j=0;j<a.dim;++j) mean[j]+=rs.back()[j];
            leaf.residual_sq+=dot(rs.back(),rs.back());
        }
        if (!rs.empty()) for (auto& y:mean) y/=float(rs.size());
        for (const auto& r:rs) centered.push_back(residual(r,mean));
        std::vector<std::pair<double,Axis>> ordered;
        for (unsigned axis=0;axis<p;++axis) {
            Vector direction(a.dim);
            if (random_axes) {
                const auto base=std::size_t((g+axis)%a.dim)*a.dim;
                std::copy_n(a.rotation.begin()+base,a.dim,direction.begin());
            } else {
                const auto base=std::size_t(axis%a.dim)*a.dim;
                std::copy_n(a.rotation.begin()+base,a.dim,direction.begin());
                for (unsigned it=0;it<40;++it) {
                    orthogonalize(direction,leaf.axes);
                    auto update=weighted_axes(centered,direction);
                    orthogonalize(update,leaf.axes);
                    if (!(dot(update,update)>1e-22f)) break;
                    direction=unit(std::move(update));
                }
            }
            for (unsigned pass=0;pass<2;++pass) orthogonalize(direction,leaf.axes);
            if (dot(direction,direction)<1e-12f)
                for (unsigned j=0;j<a.dim;++j) {
                    direction.assign(a.dim,0);direction[j]=1;
                    orthogonalize(direction,leaf.axes);
                    if (dot(direction,direction)>=1e-12f) break;
                }
            direction=unit(std::move(direction));
            const auto pivot=std::max_element(direction.begin(),direction.end(),
                [](float x,float y){return std::abs(x)<std::abs(y);});
            if (*pivot<0) for (auto& v:direction) v=-v;
            leaf.axes.push_back({direction});
        }
        for (auto axis:leaf.axes) {
            for (auto& y:axis.basis) y=unhalf(half(y));
            std::vector<float> coordinates;
            double variance=0;
            for (std::size_t i=0;i<rs.size();++i) {
                auto y=dot(rs[i],axis.basis);
                coordinates.push_back(y);
                leaf.projected_sq+=double(y)*y;
                auto delta=dot(centered[i],axis.basis);
                variance+=double(delta)*delta;
            }
            std::sort(coordinates.begin(),coordinates.end());
            if (!coordinates.empty()) {
                axis.lower=coordinates.front();axis.upper=coordinates.back();
                axis.median=median(coordinates,0);
                auto split=std::upper_bound(coordinates.begin(),coordinates.end(),axis.median)-coordinates.begin();
                axis.left=median(std::span(coordinates).first(split),axis.median);
                axis.right=median(std::span(coordinates).subspan(split),axis.median);
            }
            ordered.emplace_back(variance,std::move(axis));
        }
        std::stable_sort(ordered.begin(),ordered.end(),[](const auto& x,const auto& y){return x.first>y.first;});
        leaf.axes.clear();
        for (auto& [_,axis]:ordered) leaf.axes.push_back(std::move(axis));
    }
    for (std::size_t i=0;i<input.size();++i) {
        const auto& x=input[i];
        auto address=a.address(x);
        a.reference_addresses.push_back(address);
        if (i<32) a.conformance.emplace_back(x,address);
        for (unsigned b=0;;b=a.next(b)) {
            auto key=Prefix::of(address,b);
            auto& cell=a.reference[key];++cell.count;
            if (b<=a.tree_bits() || b<=a.tree_bits()+2*p) {
                auto r=residual(x,a.representative(key));cell.residual_sq+=dot(r,r);
            }
            if (b>=std::min(a.end(),a.tree_bits()+2*p)) break;
        }
    }
    std::sort(a.reference_addresses.begin(),a.reference_addresses.end());
    return a;
}
double variance_share(const Leaf& l,std::span<const Vector> xs,std::span<const float> anchor) {
    double total=0,projected=0;
    for (const auto& x:xs) {
        auto r=residual(x,anchor);total+=dot(r,r);
        for (const auto& axis:l.axes) {
            const auto v=dot(r,axis.basis);
            projected+=double(v)*v;
        }
    }
    return total>0?projected/total:0;
}
bool refine(std::size_t count,std::size_t cap,double own,double ref,double theta) {
    return count>cap && ref>0 && own/ref<theta;
}
double first_percentile(std::vector<double> points) {
    if (points.empty()) throw std::invalid_argument("theta requires eligible held-out leaves");
    std::sort(points.begin(),points.end());
    return points[std::size_t(std::floor(0.01*double(points.size()-1)))];
}
}
