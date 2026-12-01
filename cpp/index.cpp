#include "graticule/index.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#ifdef GRATICULE_SKMEANS
#include <superkmeans/superkmeans.h>
#endif
#ifdef GRATICULE_FAISS
#include <faiss/IndexFlat.h>
#endif

namespace graticule {
namespace {
std::vector<Vector> fit(std::span<const Vector> rows,std::size_t k,std::uint64_t seed,
                        bool production,bool super) {
#ifdef GRATICULE_SKMEANS
    if (production && super) {
        skmeans::SuperKMeansConfig config;
        config.angular=true; config.n_threads=32;config.seed=seed;
        config.sampling_fraction=1.0f;
        config.max_points_per_cluster=std::numeric_limits<std::uint32_t>::max();
        config.pruning=false;
        const auto d=rows.front().size();
        k=std::min(k,rows.size());
        std::vector<float> flat;
        flat.reserve(rows.size()*d);
        for (const auto& v:rows) flat.insert(flat.end(),v.begin(),v.end());
        skmeans::SuperKMeans trainer(k,d,config);
        auto centroids=trainer.Train(flat.data(),rows.size());
        std::vector<Vector> output;
        for (std::size_t i=0;i<k;++i)
            output.emplace_back(centroids.begin()+i*d,centroids.begin()+(i+1)*d);
        return output;
    }
#else
    if (production&&super) throw std::runtime_error("SuperKMeans is required for this baseline");
#endif
    return spherical(rows,k,25,seed,production);
}
Vector mean(const Samples& rows,std::span<const std::size_t> members) {
    Vector x(rows.front().second.size());
    for (auto idx:members) for (std::size_t d=0;d<x.size();++d) x[d]+=rows[idx].second[d];
    if (dot(x,x)>0) return unit(std::move(x));
    return x;
}
std::size_t best(std::span<const float> x,const std::vector<Vector>& centroids) {
    std::size_t which=0;float score=-std::numeric_limits<float>::infinity();
    for (std::size_t i=0;i<centroids.size();++i) {
        auto value=dot(x,centroids[i]);
        if (value>score) {score=value;which=i;}
    }
    return which;
}
void add_cell(Index& output,const Samples& samples,std::span<const std::size_t> members,
              const Vector& anchor,std::span<const float> rotation,bool own_mean=true,
              std::optional<std::span<const Vector>> vector_anchors=std::nullopt,
              const std::vector<std::uint64_t>* addresses=nullptr,const Atlas* atlas=nullptr) {
    if (members.empty()) return;
    Cell cell{own_mean?mean(samples,members):anchor,anchor,{}};
    if (vector_anchors && (!addresses||!atlas)) throw std::logic_error("missing public leaf anchors");
    cell.postings.resize(members.size());
#ifdef _OPENMP
#pragma omp parallel for if(members.size()>128) schedule(static)
#endif
    for (std::ptrdiff_t j=0;j<std::ptrdiff_t(members.size());++j) {
        const auto i=members[j];
        const auto& [id,x]=samples[i];
        const auto addr=vector_anchors?(*addresses)[i]:0;
        const auto& r=vector_anchors?(*vector_anchors)[atlas->leaf(addr)]:anchor;
        cell.postings[j]={addr,0,id,encode(x,r,rotation),false};
    }
    output.assigned+=members.size();
    output.cells.push_back(std::move(cell));
}
void tree_cells(Index& output,const Samples& samples,std::span<const std::size_t> members,
                const Vector& anchor,const Atlas& a,std::size_t capacity,std::size_t depth,
                std::uint64_t seed,bool production) {
    if (members.empty()) return;
    if (members.size()<=capacity || depth==0 || members.size()==1) {
        add_cell(output,samples,members,anchor,a.rotation);return;
    }
    std::vector<Vector> rows;
    for (auto id:members) rows.push_back(samples[id].second);
    auto centers=fit(rows,std::min<std::size_t>(a.branch,rows.size()),seed,production,false);
    std::vector<std::vector<std::size_t>> bins(centers.size());
    for (auto i:members) bins[best(samples[i].second,centers)].push_back(i);
    if (std::count_if(bins.begin(),bins.end(),[](const auto& b){return !b.empty();})<2) {
        add_cell(output,samples,members,anchor,a.rotation);return;
    }
    for (std::size_t j=0;j<bins.size();++j)
        tree_cells(output,samples,bins[j],centers[j],a,capacity,depth-1,seed+j+3,production);
}
std::vector<std::vector<std::size_t>> sign_cells(const std::vector<std::uint64_t>& keys,unsigned bits,std::size_t cap) {
    std::vector<std::size_t> order(keys.size());
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return keys[a]<keys[b];});
    std::vector<std::vector<std::size_t>> out;
    auto descend=[&](auto self,std::size_t lo,std::size_t hi,unsigned depth)->void {
        if (hi==lo) return;
        if (hi-lo<=cap || depth==bits) {
            out.emplace_back(order.begin()+lo,order.begin()+hi);return;
        }
        const auto zero=[&](std::size_t j){return ((keys[j]>>(63-depth))&1)==0;};
        const auto mid=std::partition_point(order.begin()+lo,order.begin()+hi,zero)-order.begin();
        self(self,lo,mid,depth+1);self(self,mid,hi,depth+1);
    };
    descend(descend,0,keys.size(),0);return out;
}
}
Index partition(std::string_view method,const Atlas& a,const Samples& samples,std::size_t cap,
                std::size_t count,std::uint64_t seed,double theta,bool production,const Samples* training_data) {
    Index result;
    if (samples.empty()) return result;
    if (!count||!cap) throw std::invalid_argument("invalid partition count or capacity");
    std::vector<std::size_t> ids(samples.size());
    std::iota(ids.begin(),ids.end(),0);
    if (method=="normalizer"||method=="superkmeans"||method=="flat") {
        std::vector<Vector> centroids;
        if (method=="flat") centroids=a.levels.back();
        else {
            std::vector<Vector> rows;
            for (const auto& [_,x]:(training_data?*training_data:samples)) rows.push_back(x);
            centroids=fit(rows,count,seed,production,method=="superkmeans");
        }
        std::vector<std::vector<std::size_t>> bins(centroids.size());
#ifdef GRATICULE_FAISS
        if (production) {
            faiss::IndexFlatIP centers(a.dim);
            for (const auto& v:centroids) centers.add(1,v.data());
            constexpr std::size_t batch=4096;
            for (std::size_t start=0;start<ids.size();start+=batch) {
                std::vector<float> z;
                auto n=std::min(batch,ids.size()-start);
                z.reserve(n*a.dim);
                for(std::size_t j=0;j<n;++j) {
                    const auto& v=samples[start+j].second;
                    z.insert(z.end(),v.begin(),v.end());
                }
                std::vector<faiss::idx_t> assignments(n);std::vector<float> values(n);
                centers.search(n,z.data(),1,values.data(),assignments.data());
                for(std::size_t j=0;j<n;++j) bins.at(assignments[j]).push_back(start+j);
            }
        } else
#endif
        for (auto i:ids) bins[best(samples[i].second,centroids)].push_back(i);
        for (std::size_t j=0;j<bins.size();++j) add_cell(result,samples,bins[j],centroids[j],a.rotation);
    } else if (method=="own") {
        tree_cells(result,samples,ids,mean(samples,ids),a,cap,std::min<unsigned>(8,64/a.step()),seed,production);
    } else if (method=="sign") {
        auto transform=rotation(a.dim,seed);
        auto bits=std::min<unsigned>(64,a.dim);
        std::vector<std::uint64_t> keys;
        for (const auto& [_,x]:samples) {
            std::uint64_t v=0;
            for (unsigned j=0;j<bits;++j) v=(v<<1)|(dot(x,std::span(transform).subspan(std::size_t(j)*a.dim,a.dim))>0);
            keys.push_back(v<<(64-bits));
        }
        auto cells=sign_cells(keys,bits,cap);
        for (const auto& bin:cells) add_cell(result,samples,bin,mean(samples,bin),a.rotation);
    } else if (method=="atlas"||method=="private") {
        result.public_anchors=a.levels.back();
        result.anchor_bits=a.tree_bits();
        std::vector<std::uint64_t> addresses;
        std::vector<std::vector<std::size_t>> by_leaf(a.leaves.size());
        for (auto i:ids) {
            addresses.push_back(a.address(samples[i].second));
            by_leaf[a.leaf(addresses.back())].push_back(i);
        }
        std::vector<bool> is_private(a.leaves.size());
        std::size_t private_n=0;
        if (method=="private") for (std::size_t j=0;j<by_leaf.size();++j) {
            const auto& bin=by_leaf[j];
            if (bin.size()<=cap) continue;
            const auto& l=a.leaves[j];const auto& anchor=a.levels.back()[j];
            std::vector<Vector> vectors;
            for (auto k:bin) vectors.push_back(samples[k].second);
            if (!refine(bin.size(),cap,variance_share(l,vectors,anchor),
                        l.residual_sq>0?l.projected_sq/l.residual_sq:0,theta)) continue;
            is_private[j]=true;private_n+=bin.size();
            auto centroids=fit(vectors,(bin.size()+cap-1)/cap,seed+j,production,false);
            std::vector<std::vector<std::size_t>> refined(centroids.size());
            for (auto i:bin) refined[best(samples[i].second,centroids)].push_back(i);
            for (std::size_t cluster=0;cluster<refined.size();++cluster) {
                if (refined[cluster].empty()) continue;
                add_cell(result,samples,refined[cluster],anchor,a.rotation,true,a.levels.back(),&addresses,&a);
                result.cells.back().private_cell=std::pair(j,cluster);
            }
        }
        auto layout=cover(addresses,a,cap);
        std::stable_sort(ids.begin(),ids.end(),[&](auto i,auto j){return addresses[i]<addresses[j];});
        auto at=ids.begin();
        for (auto cell:layout.cells) {
            const auto size=layout.trie.at(cell).count;
            std::vector<std::size_t> keep;
            for (std::size_t i=0;i<size;++i,++at) if (!is_private[a.leaf(addresses[*at])]) keep.push_back(*at);
            Vector anchor(a.dim);
            add_cell(result,samples,keep,anchor,a.rotation,true,a.levels.back(),&addresses,&a);
        }
        result.private_share=double(private_n)/samples.size();
    } else throw std::invalid_argument("unknown partition method");
    if (result.assigned!=samples.size()) throw std::runtime_error("partition omits rows");
    return result;
}
SearchResult scan(std::span<const Index> indexes,std::span<const float> q,
                  std::span<const float> rotation,const VectorLookup& cols,std::size_t k,
                  std::size_t budget,std::size_t nprobe,float epsilon,std::size_t second_nprobe,std::span<const Run> shared_runs,
                  const std::function<CodeView(Id)>& public_code) {
    SearchResult out;
    auto [rotated,qnorm]=prepare_query(q,rotation);
    std::vector<std::tuple<Id,float,float>> estimates;
    for (const auto& index:indexes) {
        std::vector<std::pair<float,std::size_t>> rank;
        for (std::size_t i=0;i<index.cells.size();++i) rank.emplace_back(-dot(q,index.cells[i].centroid),i);
        auto probes=(second_nprobe && &index!=&indexes.front())?second_nprobe:nprobe;
        auto stop=rank.begin()+std::min(probes,rank.size());
        std::partial_sort(rank.begin(),stop,rank.end());
        for (auto it=rank.begin();it!=stop;++it) {
            if (out.scanned_ids.size()>=budget) break;
            const auto& cell=index.cells[it->second];
            const float base=dot(q,cell.anchor);
            auto visit=[&](std::span<const Entry> rows,const Run* run) {
                if(!rows.empty())++out.ranges;
                for (const auto& p:rows) {
                    const auto anchor_score=index.public_anchors.empty()?base:
                        dot(q,index.public_anchors.at(p.address>>(64-index.anchor_bits)));
                    const auto code=run?run->code(p):(public_code?public_code(p.id):p.code.view());
                    auto score=score_code(code,rotated,qnorm,anchor_score,epsilon);
                    estimates.emplace_back(p.id,score.score-score.error,score.score+score.error);
                    out.scanned_ids.push_back(p.id);
                }
            };
            if (shared_runs.empty())visit(cell.postings,nullptr);
            else {
                const auto width=std::countr_zero(std::max<std::size_t>(2,std::bit_ceil(index.cells.size())));
                const auto prefix=Prefix::of(std::uint64_t(it->second)<<(64-width),width);
                if(indexes.size()>1&&shared_runs.size()==indexes.size()){
                    const auto& run=shared_runs[&index-&indexes.front()];
                    visit(run.range(prefix),&run);
                } else {
                    for(const auto& run:shared_runs)visit(run.range(prefix),&run);
                }
            }
        }
    }
    std::vector<float> lower;
    for (auto [_,lo,hi]:estimates) lower.push_back(lo);
    auto limit=-std::numeric_limits<float>::infinity();
    if (k && lower.size()>=k) {
        std::nth_element(lower.begin(),lower.begin()+k-1,lower.end(),std::greater<>());
        limit=lower[k-1];
    }
    std::vector<std::pair<float,Id>> exact_scores;
    for (auto [id,lo,hi]:estimates) if (hi>=limit) {
        exact_scores.emplace_back(-dot(q,cols(id)),id);++out.reranked;
    }
    auto stop=exact_scores.begin()+std::min(k,exact_scores.size());
    std::partial_sort(exact_scores.begin(),stop,exact_scores.end());
    for (auto it=exact_scores.begin();it!=stop;++it) out.ids.push_back(it->second);
    return out;
}
Index read_partition(const fs::path& path,const Atlas& atlas,const Samples& rows) {
    std::ifstream f(path);std::size_t bins,dim;
    if(!(f>>bins>>dim)||dim!=atlas.dim)throw std::runtime_error("invalid exported partition");
    std::map<Id,std::size_t> index;
    for(std::size_t i=0;i<rows.size();++i)index.emplace(rows[i].first,i);
    std::unordered_set<Id> seen;
    Index output;
    for(std::size_t j=0;j<bins;++j) {
        std::size_t size;
        if (!(f>>size)||size>rows.size())throw std::runtime_error("invalid posting count");
        Vector centroid(dim);
        for(auto& x:centroid)if(!(f>>x))throw std::runtime_error("invalid centroid");
        std::vector<std::size_t> members;
        for(std::size_t i=0;i<size;++i) {
            Id id;
            if(!(f>>id)||!seen.insert(id).second)throw std::runtime_error("duplicate or invalid posting");
            members.push_back(index.at(id));
        }
        add_cell(output,rows,members,centroid,atlas.rotation);
    }
    if(output.assigned!=rows.size())throw std::runtime_error("export does not cover all live records");
    return output;
}
Samples load_samples(const fs::path& file,Id offset,bool prepared) {
    Samples output;
    auto matrix=read_matrix(file);output.reserve(matrix.size());
    for (auto& v:matrix) output.emplace_back(offset++,prepared?std::move(v):unit(std::move(v)));
    return output;
}
std::vector<Run> make_runs(const Atlas& a,const Samples& data,std::size_t n,std::uint64_t seed,Kernel kernel) {
    if (!n||n>data.size()) throw std::invalid_argument("invalid run count");
    std::vector<std::size_t> order(data.size());
    std::iota(order.begin(),order.end(),0);
    std::mt19937_64 random(seed);
    std::shuffle(order.begin(),order.end(),random);
    std::vector<Run> runs;
    for (std::size_t j=0;j<n;++j) {
        auto start=j*data.size()/n,end=(j+1)*data.size()/n;
        std::vector<Entry> records(end-start);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::ptrdiff_t t=0;t<std::ptrdiff_t(records.size());++t) {
            const auto& [id,x]=data[order[start+t]];
            auto address=a.address(x,kernel);
            records[t]={address,0,id,encode(x,a.levels.back()[a.leaf(address)],a.rotation,kernel),false};
        }
        runs.emplace_back(std::move(records),a);
    }
    return runs;
}
std::vector<std::uint64_t> live_addresses(std::span<const Run> runs) {
    std::vector<std::uint64_t> v;
    for (auto [_,e]:newest(runs)) if (!e->deleted) v.push_back(e->address);
    return v;
}
double recall(std::span<const Id> found,std::span<const Id> truth) {
    if (truth.empty()) return 1;
    std::unordered_set<Id> matches(found.begin(),found.end());
    std::size_t n=0;
    for(auto id:truth) n+=matches.contains(id);
    return double(n)/truth.size();
}
}
