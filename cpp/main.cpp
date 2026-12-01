#include "graticule/collection.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <system_error>
#if defined(__linux__)
#include <sched.h>
#endif
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef GRATICULE_OFFICIAL_GRAPH
#include <hnswlib/hnswlib.h>
#include <hnswlib/parameter.h>
#endif

using namespace graticule;
namespace {
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}
auto sort_by_id(std::span<const Run> runs) {return newest(runs);}
std::map<Id,Vector> vecmap(const Samples& d) {return {d.begin(),d.end()};}
auto normalized_matrix(const fs::path& p) {
    auto rows=read_matrix(p);
    for(auto& v:rows)v=unit(std::move(v));
    return rows;
}
struct Args {
    std::map<std::string,std::string> values;
    std::string at(const std::string& key)const {return values.at(key);}
    std::string get(const std::string& k,const std::string& other)const {
        auto it=values.find(k);return it==values.end()?other:it->second;
    }
    std::size_t n(const std::string& k,std::size_t other=0) const{return std::stoull(get(k,std::to_string(other)));}
    double d(const std::string& k,double other=0) const{return std::stod(get(k,std::to_string(other)));}
    bool has(const std::string& k) const{return values.contains(k);}
};
class MappedVectors {
    int fd{-1};
    void* data{MAP_FAILED};
    std::size_t size{}, count{}, offset{};
    unsigned dim{};
public:
    MappedVectors(const fs::path& path,unsigned dimension):size(fs::file_size(path)),dim(dimension) {
        constexpr std::string_view magic="Graticule f32 matrix 1";
        offset=20+magic.size();
        if(size<offset)throw std::runtime_error("short vector file");
        fd=::open(path.c_str(),O_RDONLY);
        if(fd<0)throw std::system_error(errno,std::generic_category(),"open vector file");
        data=::mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        ::close(fd);
        if(data==MAP_FAILED)throw std::system_error(errno,std::generic_category(),"mmap vector file");
        const auto* raw=static_cast<const unsigned char*>(data);
        std::uint64_t length,n;
        std::uint32_t d;
        std::memcpy(&length,raw,8);std::memcpy(&d,raw+8+magic.size(),4);
        std::memcpy(&n,raw+12+magic.size(),8);
        if (length!=magic.size()||std::memcmp(raw+8,magic.data(),magic.size())||
            d!=dim||n!=(size-offset)/(sizeof(float)*dim)||offset+n*dim*sizeof(float)!=size) {
            ::munmap(data,size);
            throw std::runtime_error("invalid mapped vector matrix");
        }
        count=n;
    }
    ~MappedVectors(){::munmap(data,size);}
    MappedVectors(const MappedVectors&)=delete;
    std::size_t rows()const{return count;}
    Vector row(std::size_t i)const {
        if(i>=count) throw std::out_of_range("vector ID outside mapped collection");
        Vector output(dim);
        std::memcpy(output.data(),static_cast<const char*>(data)+offset+i*dim*sizeof(float),dim*sizeof(float));
        return output;
    }
};
VectorLookup lookup(const Args& args,unsigned dim,const std::map<Id,Vector>& vectors) {
    if(!args.n("prepared")) return [&vectors](Id id)->std::span<const float>{return vectors.at(id);};
    auto a=std::make_shared<MappedVectors>(args.at("data"),dim);
    const Id offset=args.n("offset"), second=args.n("other-offset",offset+a->rows());
    std::shared_ptr<MappedVectors> b;
    if(args.has("other"))b=std::make_shared<MappedVectors>(args.at("other"),dim);
    return [a,b,offset,second,buff=Vector{}](Id id)mutable->std::span<const float>{
        buff=(b&&id>=second)?b->row(id-second):a->row(id-offset);
        return buff;
    };
}
bool meets_recall(double measured,double target) {return measured+1e-12>=target;}
void record_metric(std::string_view key,double v) {std::cout<<"M\t"<<key<<'\t'<<v<<'\n';}
std::vector<std::vector<Id>> load_truth(const fs::path& path,std::size_t k) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("open truth");
    std::vector<std::vector<Id>> truth;
    std::string line;
    while(std::getline(in,line)) {
        std::istringstream s(line);Id id;truth.emplace_back();
        while(truth.back().size()<k && s>>id) truth.back().push_back(id);
        if (truth.back().empty()) throw std::runtime_error("empty truth row");
    }
    return truth;
}
std::vector<std::vector<Id>> truth_for(const Args& args,const std::vector<Vector>& queries,
                                       const std::map<Id,Vector>& data,std::size_t k) {
    if (args.has("truth")) {
        auto t=load_truth(args.at("truth"),k);
        if(t.size()!=queries.size()) throw std::runtime_error("truth and query lengths disagree");
        return t;
    }
    if(args.n("production")) throw std::runtime_error("production needs externally verified exact labels");
    std::vector<std::vector<Id>> t;
    for(const auto& q:queries)t.push_back(exact(q,data,k));
    return t;
}
template<class Query>
void tune_tau(const Args& args,const std::vector<Vector>& queries,const std::vector<std::vector<Id>>& truth,
              std::optional<float>& tau,const Query& query) {
    std::istringstream grid(args.at("tune-tau-grid"));
    const auto target=args.d("tau-target",.95);
    for (float threshold;grid>>threshold;) {
        tau=threshold;
        double hits=0;
        for (std::size_t i=0;i<queries.size();++i) hits+=recall(query(queries[i]).ids,truth[i]);
        const auto mean=hits/queries.size();
        std::cout<<"S\ttau\t"<<threshold<<'\t'<<mean<<'\n';
        if (meets_recall(mean,target)) {
            record_metric("tau",threshold);
            return;
        }
    }
    throw std::runtime_error("tau grid cannot reach the target");
}
Samples two_inputs(const Args& a) {
    auto d=load_samples(a.at("data"),a.n("offset"),a.n("prepared"));
    if (a.has("other")) {
        auto o=load_samples(a.at("other"),a.n("other-offset",d.size()),a.n("prepared"));
        d.insert(d.end(),std::make_move_iterator(o.begin()),std::make_move_iterator(o.end()));
    }
    return d;
}
void fit(const Args& args) {
    auto d=normalized_matrix(args.at("data"));
    const auto t=Clock::now();
    auto a=fit_atlas(d,args.n("branch"),args.n("depth"),args.n("axes"),args.n("chart-bits"),
                     args.n("seed"),args.n("production"),args.n("random-axes"));
    a.model=args.get("model","synthetic");a.revision=args.get("revision","synthetic");
    a.preprocessing=args.get("preprocessing","l2-normalized-fp32");
    a.reference_hash=args.get("reference-hash","synthetic");
    a.save(args.at("out"));
    record_metric("atlas_fit_seconds",seconds(t));
    record_metric("atlas_bytes",fs::file_size(args.at("out")));
    record_metric("references_per_leaf",double(a.reference_size)/a.leaves.size());
    record_metric("code_bytes",(a.dim+7)/8+8);
    for (std::size_t j=0;j<a.leaves.size();++j) {
        auto width=a.tree_bits();
        auto c=Prefix::of(std::uint64_t(j)<<(64-width),width);
        auto it=a.reference.find(c);
        std::cout<<"L\t"<<j<<'\t'<<(it==a.reference.end()?0:it->second.count)<<'\n';
    }
}
void attach(const Args& args) {
    auto a=Atlas::load(args.at("atlas"));
    std::ifstream f(args.at("weights"));
    auto& p=a.probe;
    f>>p.width>>p.candidates>>p.expansion_cap>>p.intercept>>p.outside;
    p.center.resize(7);p.scale.resize(7);p.weights.resize(p.width*7);
    p.bias.resize(p.width);p.output.resize(p.width);
    for(auto* v:{&p.center,&p.scale,&p.weights,&p.bias,&p.output})for(auto& x:*v) f>>x;
    float target,tau;
    p.thresholds.clear();
    while(f>>target>>tau)p.thresholds.emplace_back(target,tau);
    if(!p.width||p.scale.size()!=7||std::any_of(p.scale.begin(),p.scale.end(),[](auto x){return !(x>0);}))
        throw std::runtime_error("invalid probe artifact");
    a.save(args.at("out"));
}
std::vector<Run> from_manifest(const fs::path& dir,const Atlas& atlas,const std::string& fingerprint,bool map_codes=false) {
    std::ifstream f(dir/"manifest");
    std::string id,name;
    if (!(f>>id) || id!=fingerprint) throw std::runtime_error("incompatible atlas manifest");
    std::vector<Run> runs;
    while(f>>name) {
        if (fs::path(name).filename()!=name) throw std::runtime_error("invalid run filename");
        runs.push_back(Run::load(dir/name,atlas,map_codes));
    }
    if(runs.empty()) throw std::runtime_error("empty manifest");
    return runs;
}
void check_atlas_manifest(const fs::path& dir,const std::string& fingerprint) {
    std::ifstream f(dir/"manifest");
    std::string id;
    if (!(f>>id)||id!=fingerprint) throw std::runtime_error("incompatible atlas manifest");
}
void sync_file(const fs::path& file) {
    const int fd=::open(file.c_str(),O_RDONLY);
    if(fd<0)throw std::system_error(errno,std::generic_category(),"open path for sync");
    const int result=::fsync(fd), code=errno;
    ::close(fd);
    if(result)throw std::system_error(code,std::generic_category(),"sync path");
}
Run save_partition(const fs::path& path,const Index& index,unsigned dim) {
    const auto bins=std::max<std::size_t>(2,std::bit_ceil(index.cells.size()));
    const unsigned width=std::countr_zero(bins);
    Atlas layout;layout.dim=dim;layout.branch=bins;layout.depth=1;layout.leaves.resize(bins);
    std::vector<Entry> packed;
    std::vector<Vector> centers;
    packed.reserve(index.assigned);
    centers.reserve(index.cells.size());
    for(std::size_t j=0;j<index.cells.size();++j) {
        const auto& cell=index.cells[j];
        centers.push_back(cell.anchor);
        for(const auto& row:cell.postings) {
            packed.push_back(row);packed.back().address=std::uint64_t(j)<<(64-width);
        }
    }
    auto records=path;records+=".bin";
    auto centroids=path;centroids+=".centroids";
    Run(std::move(packed),layout).save(records,dim);
    write_matrix(centroids,centers);
    sync_file(records);sync_file(centroids);
    return Run::load(records,layout,true);
}
void commit_manifest(const fs::path& dir,const std::string& id,std::span<const std::string> names) {
    auto tmp=dir/"manifest.new";
    std::ofstream f(tmp);
    f.exceptions(std::ios::failbit|std::ios::badbit);
    f<<id<<'\n';for(const auto& n:names)f<<n<<'\n';
    f.close();
    for(const auto& n:names)sync_file(dir/n);
    sync_file(dir/"address-counts.bin");
    sync_file(tmp);fs::rename(tmp,dir/"manifest");
#if defined(__linux__)
    sync_file(dir);
#endif
}
void write_runs(const Args& args) {
    auto a=Atlas::load(args.at("atlas"));
    auto d=two_inputs(args);
    auto out=fs::path(args.at("out"));
    if(fs::exists(out/"manifest")) throw std::runtime_error("writer output already exists");
    fs::create_directories(out);
    auto t=Clock::now();
    auto runs=make_runs(a,d,args.n("runs",1),args.n("seed"),args.n("scalar")?Kernel::scalar:Kernel::native);
    std::vector<std::string> names;
    for (std::size_t i=0;i<runs.size();++i) {
        names.push_back("run-"+std::to_string(i)+".bin");runs[i].save(out/names.back(),a.dim);
    }
    save_counts(out/"address-counts.bin",live_addresses(runs));
    commit_manifest(out,args.at("atlas-hash"),names);
    record_metric("ingest_seconds",seconds(t));
}
void check_runs(const Args& args) {
    auto a=Atlas::load(args.at("atlas"));
    auto canonical=two_inputs(args);
    auto d=from_manifest(args.at("runs"),a,args.at("atlas-hash"));
    auto indexed=newest(d);
    std::size_t address_errors=0,code_errors=0;
    for (const auto& [id,x]:canonical) {
        const auto& got=*indexed.at(id);
        auto address=a.address(x);
        auto now=encode(x,a.levels.back()[a.leaf(address)],a.rotation);
        address_errors+=got.address!=address;
        code_errors+=now.signs!=got.code.signs ||
              std::bit_cast<std::uint32_t>(now.norm)!=std::bit_cast<std::uint32_t>(got.code.norm) ||
              std::bit_cast<std::uint32_t>(now.alignment)!=std::bit_cast<std::uint32_t>(got.code.alignment);
    }
    record_metric("compared_rows",canonical.size());record_metric("address_mismatches",address_errors);
    record_metric("code_mismatches",code_errors);
    if(address_errors||code_errors||indexed.size()!=canonical.size())throw std::runtime_error("writer conformance mismatch");
}
void open_or_merge(const Args& args,bool compact) {
    auto a=Atlas::load(args.at("atlas"));
    const auto start=Clock::now();
    std::size_t before=0;
    if(args.n("os-io"))before=process_write_bytes();
    auto load=[&](){
        auto runs=from_manifest(args.at("runs"),a,args.at("atlas-hash"),true);
        if(args.has("other-runs")) {
            auto r=from_manifest(args.at("other-runs"),a,args.at("atlas-hash"),true);
            runs.insert(runs.end(),std::make_move_iterator(r.begin()),std::make_move_iterator(r.end()));
        }
        return runs;
    };
    std::vector<Run> runs;
    Cover layout;
    if (!compact && args.n("disjoint")) {
        std::vector<std::uint64_t> keys;
        for(const auto* flag:{"runs","other-runs"}) if(args.has(flag)) {
            const fs::path dir=args.at(flag);
            check_atlas_manifest(dir,args.at("atlas-hash"));
            auto v=read_counts(dir/"address-counts.bin");
            keys.insert(keys.end(),v.begin(),v.end());
        }
        layout=cover(std::move(keys),a,args.n("capacity"));
    } else {
        runs=load();
        layout=cover(live_addresses(runs),a,args.n("capacity"));
    }
    if (compact) {
        fs::path dir=args.at("out");
        if(fs::exists(dir/"manifest"))throw std::runtime_error("compact destination already has a manifest");
        fs::create_directories(dir);
        auto merged=merge(runs,a);merged.save(dir/"merged.bin",a.dim);
        const std::array<std::string,1> names{"merged.bin"};
        save_counts(dir/"address-counts.bin",live_addresses(std::span(&merged,1)));
        commit_manifest(dir,args.at("atlas-hash"),names);
    }
    const auto elapsed=seconds(start);
    std::size_t write_bytes=0;
    if(args.n("os-io"))write_bytes=process_write_bytes()-before;
    record_metric(compact?"compact_seconds":"union_open_seconds",elapsed);
    record_metric("cover_cells",layout.cells.size());
    record_metric("live_rows",layout.trie.empty()?0:layout.trie.at({}).count);
    if(args.n("os-io"))record_metric("io_write_bytes",write_bytes);
    if (args.has("query")) {
        const auto query_open=Clock::now();
        if(runs.empty())runs=load();
        auto snapshot=newest(runs);
        if(args.n("disjoint") && snapshot.size()!=(layout.trie.empty()?0:layout.trie.at({}).count))
            throw std::runtime_error("snapshot is not disjoint and fully live");
        record_metric("query_initialization_seconds",seconds(query_open));
        auto data=args.n("prepared")?std::map<Id,Vector>{}:vecmap(two_inputs(args));
        auto get=lookup(args,a.dim,data);
        auto query=args.n("prepared")?read_matrix(args.at("query")):normalized_matrix(args.at("query"));
        const auto k=args.n("k",10);
        auto truth=truth_for(args,query,data,k);
        auto tau=args.has("tau")?std::optional<float>(args.d("tau")):std::nullopt;
        const auto execute=[&](const Vector& q) {
            return search(a,runs,layout,q,get,k,args.n("budget",snapshot.size()),tau,args.d("epsilon",-1),&snapshot);
        };
        if (args.has("tune-tau-grid")) tune_tau(args,query,truth,tau,execute);
        if (args.n("production")) for (const auto& q:query) (void)execute(q);
        for (std::size_t rep=0;rep<args.n("repetitions",1);++rep)
            for (std::size_t i=0;i<query.size();++i) {
                const auto t=Clock::now();
                auto r=execute(query[i]);
                const auto ms=1000*seconds(t);
                std::cout<<"Q\t"<<i<<'\t'<<rep<<'\t'<<ms<<'\t'<<r.scanned_ids.size()<<'\t'
                    <<r.reranked<<'\t'<<recall(r.ids,truth[i])<<'\t'<<recall(r.scanned_ids,truth[i])<<'\t'<<r.ranges;
                for(auto id:r.ids)std::cout<<'\t'<<id;
                std::cout<<'\n';
            }
    }
}
std::vector<Mutation> read_mutations(const Args& args) {
    std::ifstream input(args.at("operations"));
    if (!input) throw std::runtime_error("open mutation file");
    std::vector<Vector> vectors;
    if (args.has("data"))
        vectors=args.n("prepared")?read_matrix(args.at("data")):normalized_matrix(args.at("data"));
    auto next=vectors.begin();
    std::vector<Mutation> operations;
    for (std::string line;std::getline(input,line);) {
        std::istringstream row(line);
        std::string op,token,extra;
        if (!(row>>op>>token) || row>>extra) throw std::runtime_error("expected operation and ID");
        Id id{};
        const auto result=std::from_chars(token.data(),token.data()+token.size(),id);
        if (result.ec!=std::errc{} || result.ptr!=token.data()+token.size())
            throw std::runtime_error("invalid mutation ID");
        if (op=="upsert" && next!=vectors.end()) operations.push_back({id,std::move(*next++)});
        else if (op=="delete") operations.push_back({id,std::nullopt});
        else throw std::runtime_error("invalid operation or missing upsert vector");
    }
    if (!input.eof() || next!=vectors.end()) throw std::runtime_error("mutation file and new vectors disagree");
    return operations;
}
void live_collection(std::string_view command,const Args& args) {
    const auto atlas=Atlas::load(args.at("atlas"));
    const auto& hash=args.at("atlas-hash");
    const fs::path dir=args.at("store");
    CommitResult commit;
    if (command=="live-create") {
        const auto rows=args.has("data")?two_inputs(args):Samples{};
        commit=create_collection(dir,atlas,hash,rows);
    } else if (command=="live-mutate") {
        commit=mutate_collection(dir,atlas,hash,read_mutations(args));
    } else if (command=="live-compact") {
        commit=compact_collection(dir,atlas,hash);
    } else if (command=="live-refine") {
        commit=refine_collection(dir,atlas,hash,args.n("capacity"),args.d("theta"),args.n("seed"),args.n("production"));
        record_metric("private_layout_bytes",commit.private_bytes);
        record_metric("private_share",commit.private_share);
    } else if (command=="live-recover") {
        record_metric("removed_files",recover_collection(dir,atlas,hash));
        return;
    } else if (command=="live-query") {
        const auto snapshot=CollectionSnapshot::open(dir,atlas,hash);
        const bool private_search=args.n("private");
        const auto layout=private_search?Cover{}:snapshot.layout(atlas,args.n("capacity"));
        const auto queries=args.n("prepared")?read_matrix(args.at("query")):normalized_matrix(args.at("query"));
        const auto k=args.n("k",10);
        const auto budget=args.n("budget",snapshot.latest().size());
        const auto epsilon=args.d("epsilon",-1);
        const auto tau=args.has("tau")?std::optional<float>(args.d("tau")):std::nullopt;
        if (private_search && !args.n("nprobe")) throw std::invalid_argument("private query requires nprobe");
        record_metric("generation",snapshot.generation());
        record_metric("private_version",snapshot.private_version());
        for (std::size_t i=0;i<queries.size();++i) {
            if (queries[i].size()!=atlas.dim) throw std::invalid_argument("query dimension differs from atlas");
            const auto result=private_search?
                snapshot.query_private(atlas,queries[i],k,budget,args.n("nprobe"),epsilon):
                snapshot.query(atlas,layout,queries[i],k,budget,tau,epsilon);
            std::cout<<"Q\t"<<i<<'\t'<<result.scanned_ids.size()<<'\t'<<result.reranked;
            for (const auto id:result.ids) std::cout<<'\t'<<id;
            std::cout<<'\n';
        }
        return;
    } else {
        throw std::invalid_argument("unknown live collection command");
    }
    record_metric("generation",commit.generation);
}
void address_rows(const Args& args) {
    auto a=Atlas::load(args.at("atlas"));
    auto d=two_inputs(args);
    for(const auto& [id,x]:d)std::cout<<"A\t"<<id<<'\t'<<a.address(x)<<'\n';
}
void chart_coordinates(const Args& args) {
    auto a=Atlas::load(args.at("atlas"));
    const auto data=two_inputs(args);
    std::vector<std::vector<std::size_t>> bins(a.leaves.size());
    for(std::size_t i=0;i<data.size();++i)bins[a.leaf(a.address(data[i].second))].push_back(i);
    for(std::size_t j=0;j<bins.size();++j)for(auto i:bins[j]) {
        auto v=data[i].second;
        for(unsigned k=0;k<a.dim;++k)v[k]-=a.levels.back()[j][k];
        std::cout<<"C\t"<<j;
        for(const auto& axis:a.leaves[j].axes)std::cout<<'\t'<<dot(v,axis.basis);
        std::cout<<'\n';
    }
}
void probe_examples(const Args& args) {
    auto a=Atlas::load(args.at("atlas"));
    const auto d=two_inputs(args);
    const auto vectors=vecmap(d);
    auto qs=args.n("prepared")?read_matrix(args.at("query")):normalized_matrix(args.at("query"));
    std::vector<std::uint64_t> addresses;
    std::map<Id,std::uint64_t> key;
    std::vector<std::vector<Vector>> by_leaf(a.leaves.size());
    for (const auto& [id,x]:d) {
        auto address=a.address(x);addresses.push_back(address);key[id]=address;
        by_leaf[a.leaf(address)].push_back(x);
    }
    const auto ca=args.n("capacity");
    for(std::size_t j=0;j<a.leaves.size();++j) {
        auto& subset=by_leaf[j];auto& leaf=a.leaves[j];
        if(subset.size()>ca && leaf.projected_sq>0 && leaf.residual_sq>0)
            std::cout<<"T\t"<<variance_share(leaf,subset,a.levels.back()[j])/(leaf.projected_sq/leaf.residual_sq)<<'\n';
    }
    const auto c=cover(std::move(addresses),a,ca);
    const auto k=args.n("k",10),limit=args.n("candidates",128);
    auto truth=truth_for(args,qs,vectors,k);
    for(std::size_t j=0;j<qs.size();++j) {
        const auto ordered=candidates(a,c,qs[j],limit);
        double sum=0;
        std::cout<<"B\t"<<j<<'\t'<<ordered.size()<<'\n';
        for(auto cell:ordered) {
            std::size_t hits=0;
            for(auto id:truth[j])hits+=cell.contains(key.at(id));
            double mass=double(hits)/truth[j].size();sum+=mass;
            std::cout<<"F\t"<<mass;
            for(auto f:features(a,c,cell,qs[j],k))std::cout<<'\t'<<f;
            std::cout<<'\n';
        }
        std::cout<<"O\t"<<std::max(0.0,1-sum)<<'\n';
    }
}
std::vector<Samples> split(const Samples& rows,std::size_t count,std::uint64_t seed) {
    if(!count||count>rows.size())throw std::invalid_argument("invalid run count");
    std::vector<std::size_t> order(rows.size());std::iota(order.begin(),order.end(),0);
    std::mt19937_64 rng(seed);std::shuffle(order.begin(),order.end(),rng);
    std::vector<Samples> output(count);
    for(std::size_t j=0;j<count;++j)
        for(auto k=j*rows.size()/count;k<(j+1)*rows.size()/count;++k) output[j].push_back(rows[order[k]]);
    return output;
}
void bench(const Args& args) {
    auto atlas=Atlas::load(args.at("atlas"));
    auto method=args.at("method");
    if(args.n("production") && method=="synthetic-exact")throw std::invalid_argument("synthetic fixture in production");
    auto ingest=Clock::now();
    auto rows=two_inputs(args);
    const auto ingest_read_seconds=seconds(ingest);
    auto vectors=args.n("prepared")&&method!="synthetic-exact"?std::map<Id,Vector>{}:vecmap(rows);
    auto get=lookup(args,atlas.dim,vectors);
    auto qs=args.n("prepared")?read_matrix(args.at("query")):normalized_matrix(args.at("query"));
    auto k=args.n("k",10);
    auto truth=truth_for(args,qs,vectors,k);
    auto seed=args.n("seed");
    auto n=args.n("runs",1),capacity=args.n("capacity"),cells=args.n("cells",1);
    Samples training;
    if (args.has("train-data")) training=load_samples(args.at("train-data"),0,args.n("prepared"));
    auto start=Clock::now();
    std::vector<Run> runs;
    Cover layout;
    Atlas shared_layout;
    std::vector<Index> indexes;
    if (method=="graticule") {
        runs=make_runs(atlas,rows,n,seed);
        layout=cover(live_addresses(runs),atlas,capacity);
    } else if (method=="ivf-per-run") {
        for (const auto& part:split(rows,n,seed))
            indexes.push_back(partition("superkmeans",atlas,part,capacity,cells,seed,0,args.n("production")));
    } else if (method=="dual-global") {
        if (!args.has("other"))throw std::invalid_argument("dual-global needs both inputs");
        auto first=load_samples(args.at("data"),args.n("offset"),args.n("prepared"));
        auto second=load_samples(args.at("other"),args.n("other-offset",first.size()),args.n("prepared"));
        indexes.push_back(partition("superkmeans",atlas,first,capacity,cells,seed,0,args.n("production")));
        indexes.push_back(partition("superkmeans",atlas,second,capacity,args.n("other-cells",cells),seed,0,args.n("production")));
    } else if(method=="external-partition") {
        indexes.push_back(read_partition(args.at("partition-file"),atlas,rows));
    } else if (method!="synthetic-exact"&&method!="hnsw") {
        auto build=[&](std::size_t cap){
            return partition(method,atlas,rows,cap,cells,seed,args.d("theta"),args.n("production"),
                             training.empty()?nullptr:&training);
        };
        if(args.has("match-cells")&&(method=="own"||method=="sign")) {
            const auto wanted=args.n("match-cells");
            std::size_t lo=1,hi=rows.size();
            while(lo<hi) {
                auto cap=lo+(hi-lo)/2;
                if(build(cap).cells.size()>wanted)lo=cap+1;else hi=cap;
            }
            indexes.push_back(build(lo));
            record_metric("matched_capacity",lo);
            record_metric("cell_count_matches",indexes.front().cells.size()==wanted);
        } else indexes.push_back(build(capacity));
    }
#ifdef GRATICULE_OFFICIAL_GRAPH
    hnswlib::InnerProductSpace similarity(atlas.dim);
    std::vector<std::unique_ptr<hnswlib::HierarchicalNSW<float>>> graphs;
    const auto m=args.n("M",16),ef=args.n("ef-build",200);
    if(method=="hnsw") {
        for(const auto& part:split(rows,n,seed)) {
            auto graph=std::make_unique<hnswlib::HierarchicalNSW<float>>(&similarity,part.size(),m,ef,seed);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(std::ptrdiff_t i=0;i<std::ptrdiff_t(part.size());++i)
                graph->addPoint(part[i].second.data(),part[i].first);
            graphs.push_back(std::move(graph));
        }
    }
#else
    if (method=="hnsw") throw std::runtime_error("official HNSW integration needs HNSW_MERGE_SOURCE");
#endif
    if ((method=="flat"||method=="superkmeans") && args.n("shared-runs")) {
        auto& index=indexes.front();
        const auto cells=std::max<std::size_t>(2,std::bit_ceil(index.cells.size()));
        const unsigned width=std::countr_zero(cells);
        shared_layout.dim=atlas.dim;shared_layout.branch=cells;shared_layout.depth=1;
        shared_layout.leaves.resize(cells);
        std::vector<std::vector<Entry>> slices(n);
        auto membership=split(rows,n,seed);
        std::map<Id,std::size_t> run_for;
        for(std::size_t i=0;i<n;++i)for(const auto& [id,_]:membership[i])run_for[id]=i;
        for(std::size_t i=0;i<index.cells.size();++i)for(auto& e:index.cells[i].postings) {
            auto& out=slices.at(run_for.at(e.id));
            out.push_back(e);out.back().address=std::uint64_t(i)<<(64-width);
        }
        for(auto& slice:slices)runs.emplace_back(std::move(slice),shared_layout);
    }
    if(args.has("durable-dir")) {
        auto path=fs::path(args.at("durable-dir"));fs::create_directories(path);
        for(std::size_t i=0;i<runs.size();++i) {
            auto f=path/("run-"+std::to_string(i)+".bin");
            runs[i].save(f,atlas.dim);sync_file(f);
            runs[i]=Run::load(f,method=="graticule"?atlas:shared_layout,true);
        }
        if(method=="ivf-per-run")for(std::size_t j=0;j<indexes.size();++j)
            runs.push_back(save_partition(path/("ivf-"+std::to_string(j)),indexes[j],atlas.dim));
#ifdef GRATICULE_OFFICIAL_GRAPH
        for(std::size_t i=0;i<graphs.size();++i) {
            auto f=path/("graph-"+std::to_string(i)+".bin");
            graphs[i]->saveIndex(f.string());sync_file(f);
        }
#endif
    }
    if(!runs.empty()&&method!="graticule")
        for(auto& ix:indexes)for(auto& cell:ix.cells)cell.postings.clear();
    const auto build_seconds=seconds(start);
    record_metric("bulk_build_seconds",build_seconds+ingest_read_seconds);
    auto occupied=layout.cells.size();
    if (!indexes.empty()) {
        for (const auto& ix:indexes) occupied+=ix.cells.size();
        record_metric("private_share",indexes.front().private_share);
    }
    record_metric("occupied_cells",occupied);
    auto budget=args.n("budget",rows.size());
    auto nprobe=args.n("nprobe",std::numeric_limits<std::size_t>::max());
    auto second_nprobe=args.n("second-nprobe");
    auto ef_search=args.n("ef-search",64);
    auto tau=args.has("tau")?std::optional<float>(args.d("tau")):std::nullopt;
#ifdef _OPENMP
    auto workers=omp_get_max_threads();omp_set_num_threads(1);
#endif
#if defined(__linux__)
    cpu_set_t saved;
    bool pin=args.n("production");
    if(pin) {
        if(sched_getaffinity(0,sizeof(saved),&saved))throw std::system_error(errno,std::generic_category(),"get CPU affinity");
        cpu_set_t one;CPU_ZERO(&one);
        for(int i=0;i<CPU_SETSIZE;++i)if(CPU_ISSET(i,&saved)){CPU_SET(i,&one);break;}
        if(sched_setaffinity(0,sizeof(one),&one))throw std::system_error(errno,std::generic_category(),"pin query CPU");
    }
#endif
    auto snapshot=newest(runs);
    auto query=[&](const Vector& q) {
        if(method=="graticule") return search(atlas,runs,layout,q,get,k,budget,tau,args.d("epsilon",-1),&snapshot);
        if(method=="synthetic-exact") {
            SearchResult r;r.ids=exact(q,vectors,k);for(const auto& [id,_]:vectors)r.scanned_ids.push_back(id);return r;
        }
#ifdef GRATICULE_OFFICIAL_GRAPH
        if(method=="hnsw") {
            std::vector<std::pair<float,Id>> ids;
            for(auto& graph:graphs) {
                graph->setEf(ef_search);auto hits=graph->searchKnn(q.data(),k);
                while(!hits.empty()) {ids.push_back(hits.top());hits.pop();}
            }
            std::sort(ids.begin(),ids.end());
            SearchResult r;for(std::size_t i=0;i<std::min(k,ids.size());++i)r.ids.push_back(ids[i].second);
            return r;
        }
#endif
        return scan(indexes,q,atlas.rotation,get,k,budget,nprobe,args.d("epsilon",-1),second_nprobe,
                    (args.n("shared-runs")||method=="ivf-per-run")?std::span<const Run>(runs):std::span<const Run>{});
    };
    if(args.has("tune-budget")) {
        auto target=args.d("tune-budget");
        auto at=[&](std::size_t b) {
            budget=b;
            double total=0;
            for(std::size_t i=0;i<qs.size();++i)total+=recall(query(qs[i]).ids,truth[i]);
            const auto observed=total/qs.size();
            std::cout<<"S\tbudget\t"<<b<<'\t'<<observed<<'\n';
            return observed;
        };
        std::size_t lo=1,hi=rows.size();
        if(!meets_recall(at(hi),target))throw std::runtime_error("scan budget cannot reach recall target");
        while(lo<hi) {
            auto mid=lo+(hi-lo)/2;
            if(meets_recall(at(mid),target))hi=mid;else lo=mid+1;
        }
        budget=lo;record_metric("budget",budget);
    }
    if (args.has("tune-nprobe")) {
        auto target=args.d("tune-nprobe");
        auto hi=std::size_t(1);
        for (const auto& ix:indexes) hi=std::max(hi,ix.cells.size());
        auto at=[&](std::size_t probes) {
            nprobe=probes;
            double total=0;
            for (std::size_t i=0;i<qs.size();++i)total+=recall(query(qs[i]).ids,truth[i]);
            const auto observed=total/qs.size();
            std::cout<<"S\tnprobe\t"<<probes<<'\t'<<observed<<'\n';
            return observed;
        };
        std::size_t lo=1;
        if(!meets_recall(at(hi),target))throw std::runtime_error("maximum nprobe cannot reach target");
        while(lo<hi) {
            auto mid=lo+(hi-lo)/2;
            if(meets_recall(at(mid),target))hi=mid;else lo=mid+1;
        }
        nprobe=lo;record_metric("nprobe",nprobe);
    }
    if(args.has("tune-ef")) {
        auto target=args.d("tune-ef");
        auto at=[&](std::size_t value) {
            ef_search=value;double total=0;
            for(std::size_t i=0;i<qs.size();++i)total+=recall(query(qs[i]).ids,truth[i]);
            return total/qs.size();
        };
        auto lo=k,hi=args.n("ef-max",4096);
        if(!meets_recall(at(hi),target))throw std::runtime_error("maximum efSearch cannot reach the target");
        while(lo<hi) {auto mid=lo+(hi-lo)/2;if(meets_recall(at(mid),target))hi=mid;else lo=mid+1;}
        ef_search=lo;record_metric("ef_search",ef_search);
    }
    if(args.has("tune-joint")) {
        if(indexes.size()!=2)throw std::invalid_argument("joint tuning requires two indexes");
        auto grid=[](std::size_t n){
            std::vector<std::size_t> out;
            for(std::size_t l=1;l<n;l*=2)out.push_back(l);
            out.push_back(n);return out;
        };
        double fastest=std::numeric_limits<double>::infinity();
        std::pair<std::size_t,std::size_t> winner{};
        for(auto left:grid(indexes[0].cells.size()))for(auto right:grid(indexes[1].cells.size())) {
            nprobe=left;second_nprobe=right;
            for(auto& q:qs)(void)query(q);
            double hits=0,elapsed=0;
            for(std::size_t i=0;i<qs.size();++i) {
                auto now=Clock::now();auto res=query(qs[i]);elapsed+=seconds(now);
                hits+=recall(res.ids,truth[i]);
            }
            std::cout<<"J\t"<<left<<'\t'<<right<<'\t'<<hits/qs.size()<<'\t'<<elapsed<<'\n';
            if(meets_recall(hits/qs.size(),args.d("tune-joint"))&&elapsed<fastest) {
                fastest=elapsed;winner={left,right};
            }
        }
        if(!winner.first)throw std::runtime_error("no joint probe point at target");
        nprobe=winner.first;second_nprobe=winner.second;
        record_metric("left_nprobe",nprobe);record_metric("right_nprobe",second_nprobe);
    }
    if (args.has("tune-tau-grid")) tune_tau(args,qs,truth,tau,query);
    if(args.n("first-query")) {
        auto now=Clock::now();(void)query(qs.front());
        record_metric("first_query_seconds",ingest_read_seconds+build_seconds+seconds(now));
    }
    for(const auto& q:qs)(void)query(q);
    for(std::size_t rep=0;rep<args.n("repetitions",1);++rep)
        for(std::size_t j=0;j<qs.size();++j) {
            auto begin=Clock::now();auto r=query(qs[j]);auto ms=1000*seconds(begin);
            const auto cov=method=="hnsw"?-1:recall(r.scanned_ids,truth[j]);
            std::cout<<"Q\t"<<j<<'\t'<<rep<<'\t'<<ms<<'\t'<<r.scanned_ids.size()<<'\t'
               <<r.reranked<<'\t'<<recall(r.ids,truth[j])<<'\t'<<cov<<'\t'<<r.ranges;
            for(auto id:r.ids)std::cout<<'\t'<<id;
            std::cout<<'\n';
        }
#ifdef _OPENMP
    omp_set_num_threads(workers);
#endif
#if defined(__linux__)
    if(pin && sched_setaffinity(0,sizeof(saved),&saved))throw std::system_error(errno,std::generic_category(),"restore CPU affinity");
#endif
    if(args.n("compact")) {
        auto begin=Clock::now();
        if(method=="graticule") {
            auto merged=merge(runs,atlas);
            if(args.has("durable-dir")) {
                auto file=fs::path(args.at("durable-dir"))/"merged.bin";
                merged.save(file,atlas.dim);sync_file(file);
            }
        } else if(method=="ivf-per-run") {
            auto merged=partition("superkmeans",atlas,rows,capacity,cells,seed,0,args.n("production"));
            if(args.has("durable-dir"))save_partition(fs::path(args.at("durable-dir"))/"merged-ivf",merged,atlas.dim);
            record_metric("merged_rows",merged.assigned);
        }
#ifdef GRATICULE_OFFICIAL_GRAPH
        else if(method=="hnsw") {
            hnswlib::Parameters p;
            p.Set<bool>("early_terminate",false);
            p.Set<float>("et_ratio",0.25f);
            p.Set<int>("local_ef",ef);
            p.Set<int>("self_ef",ef);
            p.Set<std::string>("method","RGTM");
            p.Set<std::string>("merge_order_selection","unweighted-graph");
            p.Set<std::string>("merge_order_file","None");
            p.Set<bool>("print",false);
            std::vector<hnswlib::HierarchicalNSW<float>*> inputs;
            std::vector<Id> canonical_ids;
            canonical_ids.reserve(rows.size());
            for (const auto& graph:graphs) {
                inputs.push_back(graph.get());
                // The official merger uses each input's external labels as local array offsets.
                for (hnswlib::tableint i=0;i<graph->cur_element_count;++i) {
                    canonical_ids.push_back(graph->getExternalLabel(i));
                    graph->setExternalLabel(i,i);
                }
            }
            hnswlib::MergeHierarchicalNSW<float> merged(&similarity,rows.size(),m,ef);
            merged.mgraph_merge(inputs.size(),inputs,p);
            if (merged.cur_element_count!=rows.size()) throw std::runtime_error("incomplete HNSW compaction");
            for (hnswlib::tableint i=0;i<merged.cur_element_count;++i) {
                const auto global=merged.getExternalLabel(i);
                if (global!=i) throw std::runtime_error("unexpected HNSW merge label");
                merged.setExternalLabel(i,canonical_ids[i]);
            }
            if(args.has("durable-dir")) {
                auto file=fs::path(args.at("durable-dir"))/"merged.hnsw";
                merged.saveIndex(file.string());sync_file(file);
            }
            record_metric("compact_seconds",seconds(begin));
            merged.setEf(ef_search);
            double recall_sum=0;
            for (std::size_t j=0;j<qs.size();++j) {
                auto hits=merged.searchKnn(qs[j].data(),k);
                std::vector<Id> ids;
                while (!hits.empty()) {ids.push_back(hits.top().second);hits.pop();}
                recall_sum+=recall(ids,truth[j]);
            }
            record_metric("hnsw_compacted_recall",recall_sum/qs.size());
        }
#endif
        else if(method=="flat"||method=="superkmeans") {
            if (!args.n("shared-runs")) throw std::invalid_argument("shared index needs physical runs");
            auto merged=merge(runs,shared_layout);
            if(args.has("durable-dir")) {
                auto file=fs::path(args.at("durable-dir"))/"merged.bin";
                merged.save(file,atlas.dim);sync_file(file);
            }
            record_metric("merged_rows",merged.entries.size());
        }
        if (method!="hnsw") record_metric("compact_seconds",seconds(begin));
#ifdef GRATICULE_OFFICIAL_GRAPH
        if(method=="hnsw") {
            auto rebuild=Clock::now();
            hnswlib::HierarchicalNSW<float> whole(&similarity,rows.size(),m,ef,seed);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(std::ptrdiff_t i=0;i<std::ptrdiff_t(rows.size());++i)whole.addPoint(rows[i].second.data(),rows[i].first);
            if(args.has("durable-dir")) {
                auto file=fs::path(args.at("durable-dir"))/"rebuilt.hnsw";
                whole.saveIndex(file.string());
                sync_file(file);
            }
            record_metric("hnsw_full_rebuild_seconds",seconds(rebuild));
        }
#endif
    }
}
}
int main(int argc,char** argv) {
    std::cout<<std::setprecision(12);
    try {
        if(argc<2||argc%2)throw std::invalid_argument("command followed by --key value pairs");
        Args args;
        for(int i=2;i<argc;i+=2) {
            std::string key=argv[i];
            if(!key.starts_with("--")||!args.values.try_emplace(key.substr(2),argv[i+1]).second)
                throw std::invalid_argument("invalid or repeated flag");
        }
#ifdef _OPENMP
        omp_set_num_threads(args.n("threads",1));
#endif
        std::string command=argv[1];
        if(command=="kernel") {
#if defined(__aarch64__)
            record_metric("neon",1);
#elif defined(__x86_64__)
            record_metric("avx2",__builtin_cpu_supports("avx2"));
            record_metric("avx512f",__builtin_cpu_supports("avx512f"));
#endif
        } else if(command=="normalize")write_matrix(args.at("out"),normalized_matrix(args.at("data")));
        else if(command=="fit")fit(args);
        else if(command=="attach")attach(args);
        else if(command=="write")write_runs(args);
        else if(command=="check")check_runs(args);
        else if(command=="open"||command=="merge")open_or_merge(args,command=="merge");
        else if(command.starts_with("live-"))live_collection(command,args);
        else if(command=="address")address_rows(args);
        else if(command=="chart-coordinates")chart_coordinates(args);
        else if(command=="probe-examples")probe_examples(args);
        else if(command=="bench")bench(args);
        else throw std::invalid_argument("unknown command "+command);
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"graticule: "<<e.what()<<'\n';return 1;
    }
}
