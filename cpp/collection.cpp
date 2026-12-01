#include "graticule/collection.hpp"
#include "collection_storage.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <system_error>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace graticule {
namespace {
using Generation=std::uint64_t;
struct Manifest {
    Generation generation{}, private_version{};
    std::vector<Generation> runs, segments;
};

class Descriptor {
    int fd_;
public:
    Descriptor(const fs::path& path,int flags):fd_(::open(path.c_str(),flags|O_CLOEXEC,0644)) {
        if (fd_<0) throw std::system_error(errno,std::generic_category(),"open "+path.string());
    }
    ~Descriptor() {::close(fd_);}
    Descriptor(const Descriptor&)=delete;
    int get() const {return fd_;}
};
class CollectionLock {
    Descriptor file_;
public:
    CollectionLock(const fs::path& dir,bool write,bool create=false)
        :file_(dir/"LOCK",(create?O_CREAT:0)|(write?O_RDWR:O_RDONLY)) {
        while (::flock(file_.get(),write?LOCK_EX:LOCK_SH)) {
            if (errno!=EINTR) throw std::system_error(errno,std::generic_category(),"lock collection");
        }
    }
};

void sync_path(const fs::path& path) {
    const Descriptor file(path,O_RDONLY);
    if (::fsync(file.get())) throw std::system_error(errno,std::generic_category(),"sync "+path.string());
}
fs::path object(const fs::path& dir,Generation gen,std::string_view suffix) {
    return dir/(std::to_string(gen)+std::string(suffix));
}
void check_hash(std::string_view hash) {
    if (hash.size()!=64 || hash.find_first_not_of("0123456789abcdef")!=std::string_view::npos)
        throw std::invalid_argument("expected lowercase atlas SHA-256");
}
Generation parse_generation(std::string_view token) {
    Generation n{};
    const auto result=std::from_chars(token.data(),token.data()+token.size(),n);
    if (result.ec!=std::errc{} || result.ptr!=token.data()+token.size())
        throw std::runtime_error("invalid manifest number");
    return n;
}
Manifest read_manifest(const fs::path& dir,std::string_view hash) {
    check_hash(hash);
    std::ifstream file(dir/"CURRENT");
    std::string tag,stored_hash,token;
    std::getline(file,tag);
    if (tag!="Graticule collection 1" || !(file>>stored_hash) || stored_hash!=hash)
        throw std::runtime_error("missing or incompatible collection manifest");
    const auto number=[&] {
        if (!(file>>token)) throw std::runtime_error("truncated collection manifest");
        return parse_generation(token);
    };
    Manifest out;
    out.generation=number();
    out.private_version=number();
    if (!out.generation || out.private_version>out.generation)
        throw std::runtime_error("invalid collection generation");
    for (auto* objects:{&out.runs,&out.segments}) {
        const auto count=number();
        for (Generation i=0;i<count;++i) {
            const auto n=number();
            if (!n || n>out.generation || (!objects->empty() && n<=objects->back()))
                throw std::runtime_error("invalid collection object reference");
            objects->push_back(n);
        }
    }
    if (out.runs.empty() || file>>token) throw std::runtime_error("invalid collection manifest");
    return out;
}
void publish(const fs::path& dir,std::string_view hash,const Manifest& manifest,
             std::span<const fs::path> added,const CommitObserver& observe) {
    for (const auto& path:added) sync_path(path);
    const auto pending=dir/"CURRENT.new";
    std::ofstream file(pending);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file<<"Graticule collection 1\n"<<hash<<' '<<manifest.generation<<' '<<manifest.private_version<<'\n';
    for (const auto* objects:{&manifest.runs,&manifest.segments}) {
        file<<objects->size();
        for (const auto n:*objects) file<<' '<<n;
        file<<'\n';
    }
    file.close();
    sync_path(pending);
    sync_path(dir);
    if (observe) observe(CommitPoint::staged);
    fs::rename(pending,dir/"CURRENT");
    sync_path(dir);
    if (observe) observe(CommitPoint::published);
}
std::size_t remove_unreferenced(const fs::path& dir,const Manifest& manifest) {
    std::set<fs::path> keep{object(dir,manifest.generation,".counts")};
    if (manifest.private_version) keep.insert(object(dir,manifest.private_version,".private"));
    for (auto n:manifest.runs) keep.insert(object(dir,n,".run"));
    for (auto n:manifest.segments) keep.insert(object(dir,n,".vectors"));
    std::size_t removed=0;
    for (const auto& entry:fs::directory_iterator(dir)) {
        const auto& path=entry.path();
        const auto ext=path.extension();
        const auto stem=path.stem().string();
        const bool owned=(ext==".counts" || ext==".private" || ext==".run" || ext==".vectors") &&
                         !stem.empty() && stem.find_first_not_of("0123456789")==std::string::npos;
        if ((path.filename()=="CURRENT.new" || (owned && !keep.contains(path))) &&
            fs::is_regular_file(entry.symlink_status())) removed+=fs::remove(path);
    }
    if (removed) sync_path(dir);
    return removed;
}
std::vector<Run> load_runs(const fs::path& dir,const Atlas& atlas,const Manifest& manifest) {
    std::vector<Run> runs;
    runs.reserve(manifest.runs.size());
    for (const auto generation:manifest.runs)
        runs.push_back(Run::load(object(dir,generation,".run"),atlas,true));
    return runs;
}
using Segments=std::map<Generation,std::unique_ptr<VectorSegment>>;
Segments load_segments(const fs::path& dir,unsigned dim,const Manifest& m) {
    Segments segments;
    for (const auto n:m.segments)
        segments.emplace(n,std::make_unique<VectorSegment>(object(dir,n,".vectors"),dim));
    return segments;
}
std::vector<std::uint64_t> counts(const std::map<Id,const Entry*>& winners) {
    std::vector<std::uint64_t> out;
    for (const auto& [id,entry]:winners) if (!entry->deleted) out.push_back(entry->address);
    std::ranges::sort(out);
    return out;
}
void verify_segments(const Segments& segments,const std::map<Id,const Entry*>& winners) {
    for (const auto& [id,entry]:winners)
        if (!entry->deleted && !segments.at(entry->sequence)->contains(id))
            throw std::runtime_error("missing canonical vector version");
}
std::optional<Index> private_layout(const fs::path& dir,const Atlas& atlas,const Manifest& manifest,
                                    const std::map<Id,const Entry*>& winners,std::size_t live) {
    if (!manifest.private_version) return std::nullopt;
    auto index=load_private(object(dir,manifest.private_version,".private"),atlas);
    if (index.assigned!=live) throw std::runtime_error("incomplete private layout");
    std::set<Id> seen;
    for (const auto& cell:index.cells) for (const auto& row:cell.postings) {
        const auto* latest=winners.at(row.id);
        if (latest->deleted || latest->address!=row.address || !seen.insert(row.id).second)
            throw std::runtime_error("private layout disagrees with snapshot");
    }
    return index;
}
Generation advance(const Manifest& m) {
    if (m.generation==std::numeric_limits<Generation>::max()) throw std::overflow_error("collection generation");
    return m.generation+1;
}
Entry encode_entry(const Atlas& atlas,Id id,Generation seq,const Vector& vector) {
    if (vector.size()!=atlas.dim || !std::ranges::all_of(vector,[](float x){return std::isfinite(x);}) ||
        std::abs(dot(vector,vector)-1)>0.001f)
        throw std::invalid_argument("expected finite, unit-length collection vector");
    const auto address=atlas.address(vector);
    return {address,seq,id,encode(vector,atlas.levels.back()[atlas.leaf(address)],atlas.rotation),false};
}
}

struct CollectionSnapshot::State {
    Manifest manifest;
    std::vector<Run> runs;
    Segments segments;
    std::map<Id,const Entry*> winners;
    std::vector<std::uint64_t> addresses;
    std::optional<Index> private_index;
    std::map<Id,const Run*> owners;

    State(const fs::path& dir,const Atlas& atlas,std::string_view hash)
        :manifest(read_manifest(dir,hash)),runs(load_runs(dir,atlas,manifest)),
         segments(load_segments(dir,atlas.dim,manifest)),winners(newest(runs)),
         addresses(read_counts(object(dir,manifest.generation,".counts"))),
         private_index(private_layout(dir,atlas,manifest,winners,addresses.size())) {
        if (addresses!=counts(winners)) throw std::runtime_error("counts disagree with live snapshot");
        verify_segments(segments,winners);
        if (private_index) for (const auto& run:runs) for (const auto& row:run.entries)
            if (!row.deleted && winners.at(row.id)==&row) owners.emplace(row.id,&run);
    }
};

CollectionSnapshot CollectionSnapshot::open(const fs::path& dir,const Atlas& atlas,std::string_view hash) {
    const CollectionLock lock(dir,false);
    return CollectionSnapshot(std::make_shared<State>(dir,atlas,hash));
}
std::uint64_t CollectionSnapshot::generation() const {return state_->manifest.generation;}
std::uint64_t CollectionSnapshot::private_version() const {return state_->manifest.private_version;}
const std::map<Id,const Entry*>& CollectionSnapshot::latest() const {return state_->winners;}
Vector CollectionSnapshot::vector(Id id) const {
    const auto* record=latest().at(id);
    if (record->deleted) throw std::out_of_range("ID is deleted");
    return state_->segments.at(record->sequence)->row(id);
}
Cover CollectionSnapshot::layout(const Atlas& atlas,std::size_t capacity) const {
    return cover(state_->addresses,atlas,capacity);
}
SearchResult CollectionSnapshot::query(const Atlas& atlas,const Cover& layout,std::span<const float> q,
                                       std::size_t k,std::size_t budget,std::optional<float> tau,float epsilon) const {
    auto get=[this,buf=Vector{}](Id id)mutable->std::span<const float>{buf=vector(id);return buf;};
    return search(atlas,state_->runs,layout,q,get,k,budget,tau,epsilon,&state_->winners);
}
SearchResult CollectionSnapshot::query_private(const Atlas& atlas,std::span<const float> q,std::size_t k,
                                                std::size_t budget,std::size_t nprobe,float epsilon) const {
    if (!state_->private_index) throw std::runtime_error("snapshot has no published private layout");
    auto get=[this,buf=Vector{}](Id id)mutable->std::span<const float>{buf=vector(id);return buf;};
    auto code=[this](Id id){return state_->owners.at(id)->code(*latest().at(id));};
    return scan(std::span(&*state_->private_index,1),q,atlas.rotation,get,k,budget,nprobe,epsilon,0,{},code);
}
CommitResult create_collection(const fs::path& dir,const Atlas& atlas,std::string_view hash,
                               const Samples& samples,const CommitObserver& observe) {
    check_hash(hash);
    if (fs::create_directory(dir)) {
        sync_path(fs::canonical(dir).parent_path());
    } else if (!fs::exists(dir/"LOCK") && !fs::is_empty(dir)) {
        throw std::runtime_error("expected a new or managed collection directory");
    }
    const CollectionLock lock(dir,true,true);
    if (fs::exists(dir/"CURRENT") || fs::exists(dir/"manifest"))
        throw std::runtime_error("collection already exists");
    remove_unreferenced(dir,{});
    Samples rows=samples;
    std::ranges::sort(rows,{},&Samples::value_type::first);
    std::vector<Entry> entries;
    for (const auto& [id,v]:rows) entries.push_back(encode_entry(atlas,id,1,v));
    Run run(std::move(entries),atlas);
    const std::array files{object(dir,1,".run"),object(dir,1,".counts"),object(dir,1,".vectors")};
    run.save(files[0],atlas.dim);
    save_counts(files[1],live_addresses(std::span(&run,1)));
    const Manifest m{1,0,{1},rows.empty()?std::vector<Generation>{}:std::vector<Generation>{1}};
    if (!rows.empty()) save_segment(files[2],atlas.dim,rows);
    publish(dir,hash,m,std::span(files).first(rows.empty()?2:3),observe);
    return {1};
}
CommitResult mutate_collection(const fs::path& dir,const Atlas& atlas,std::string_view hash,
                               const std::vector<Mutation>& operations,const CommitObserver& observe) {
    if (operations.empty()) throw std::invalid_argument("empty mutation batch");
    const CollectionLock lock(dir,true);
    auto manifest=read_manifest(dir,hash);
    auto runs=load_runs(dir,atlas,manifest);
    const auto previous=newest(runs);
    const auto seq=advance(manifest);
    std::map<Id,const Mutation*> ordered;
    for (const auto& op:operations)
        if (!ordered.emplace(op.id,&op).second) throw std::invalid_argument("repeated ID in mutation batch");
    Samples rows;
    std::vector<Entry> entries;
    for (const auto& [id,op]:ordered) {
        if (op->vector) {
            entries.push_back(encode_entry(atlas,id,seq,*op->vector));
            rows.emplace_back(id,*op->vector);
        } else {
            const auto old=previous.find(id);
            if (old==previous.end() || old->second->deleted) throw std::out_of_range("cannot delete absent ID");
            entries.push_back({old->second->address,seq,id,{},true});
        }
    }
    remove_unreferenced(dir,manifest);
    runs.emplace_back(std::move(entries),atlas);
    const std::array files{object(dir,seq,".run"),object(dir,seq,".counts"),object(dir,seq,".vectors")};
    runs.back().save(files[0],atlas.dim);
    save_counts(files[1],live_addresses(runs));
    if (!rows.empty()) {
        save_segment(files[2],atlas.dim,rows);
        manifest.segments.push_back(seq);
    }
    manifest.generation=seq;
    manifest.private_version=0;
    manifest.runs.push_back(seq);
    publish(dir,hash,manifest,std::span(files).first(rows.empty()?2:3),observe);
    return {seq};
}
CommitResult compact_collection(const fs::path& dir,const Atlas& atlas,std::string_view hash,
                                const CommitObserver& observe) {
    const CollectionLock lock(dir,true);
    auto manifest=read_manifest(dir,hash);
    auto runs=load_runs(dir,atlas,manifest);
    auto compacted=merge(runs,atlas);
    remove_unreferenced(dir,manifest);
    const auto seq=advance(manifest);
    const std::array files{object(dir,seq,".run"),object(dir,seq,".counts")};
    compacted.save(files[0],atlas.dim);
    save_counts(files[1],live_addresses(std::span(&compacted,1)));
    std::set<Generation> segments;
    for (const auto& entry:compacted.entries) segments.insert(entry.sequence);
    manifest.segments.assign(segments.begin(),segments.end());
    manifest.generation=seq;
    manifest.runs={seq};
    publish(dir,hash,manifest,files,observe);
    return {seq};
}
CommitResult refine_collection(const fs::path& dir,const Atlas& atlas,std::string_view hash,
                               std::size_t capacity,double theta,std::uint64_t seed,bool production,
                               const CommitObserver& observe) {
    if (!capacity || !std::isfinite(theta) || theta<0) throw std::invalid_argument("invalid private fit parameters");
    const CollectionLock lock(dir,true);
    auto manifest=read_manifest(dir,hash);
    auto runs=load_runs(dir,atlas,manifest);
    const auto winners=newest(runs);
    const auto segments=load_segments(dir,atlas.dim,manifest);
    Samples samples;
    for (const auto& [id,row]:winners)
        if (!row->deleted) samples.emplace_back(id,segments.at(row->sequence)->row(id));
    const auto layout=partition("private",atlas,samples,capacity,1,seed,theta,production);
    remove_unreferenced(dir,manifest);
    const auto seq=advance(manifest);
    const std::array files{object(dir,seq,".private"),object(dir,seq,".counts")};
    save_private(files[0],atlas,layout,capacity,theta,seed);
    save_counts(files[1],counts(winners));
    const auto bytes=fs::file_size(files[0]);
    manifest.generation=manifest.private_version=seq;
    publish(dir,hash,manifest,files,observe);
    return {seq,bytes,layout.private_share};
}
std::size_t recover_collection(const fs::path& dir,const Atlas& atlas,std::string_view hash) {
    const CollectionLock lock(dir,true);
    const auto manifest=read_manifest(dir,hash);
    const auto runs=load_runs(dir,atlas,manifest);
    const auto winners=newest(runs);
    const auto addresses=read_counts(object(dir,manifest.generation,".counts"));
    if (addresses!=counts(winners)) throw std::runtime_error("counts disagree with live snapshot");
    verify_segments(load_segments(dir,atlas.dim,manifest),winners);
    static_cast<void>(private_layout(dir,atlas,manifest,winners,addresses.size()));
    return remove_unreferenced(dir,manifest);
}
}
