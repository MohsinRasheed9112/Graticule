#include "collection_storage.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <system_error>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace graticule {
namespace {
class Out {
    std::ofstream f;
public:
    explicit Out(const fs::path& p):f(p,std::ios::binary|std::ios::trunc) {
        f.exceptions(std::ios::badbit|std::ios::failbit);
    }
    void word(std::uint64_t x,unsigned bytes=8) {
        for (unsigned i=0;i<bytes;++i) f.put(char((x>>(i*8))&255));
    }
    void f32(float x) {word(std::bit_cast<std::uint32_t>(x),4);}
    void f64(double x) {word(std::bit_cast<std::uint64_t>(x));}
    void str(const std::string& s) {word(s.size());f.write(s.data(),s.size());}
    void raw(std::span<const std::uint8_t> b) {f.write(reinterpret_cast<const char*>(b.data()),b.size());}
    void vec(std::span<const float> x,bool fp16=false) {
        if (!fp16 && std::endian::native==std::endian::little) {
            f.write(reinterpret_cast<const char*>(x.data()),x.size_bytes());
            return;
        }
        for (float v:x) if (fp16) word(half(v),2); else f32(v);
    }
    void done() {f.close();}
};
class In {
    std::ifstream f;
    std::size_t remaining;
public:
    explicit In(const fs::path& p):f(p,std::ios::binary),remaining(fs::file_size(p)) {
        f.exceptions(std::ios::badbit|std::ios::failbit);
    }
    void raw(void* x,std::size_t size) {
        if (size>remaining) throw std::runtime_error("truncated binary file");
        f.read(static_cast<char*>(x),size);remaining-=size;
    }
    void skip(std::size_t size) {
        if (size>remaining) throw std::runtime_error("truncated binary file");
        f.seekg(size,std::ios::cur);remaining-=size;
    }
    auto word(unsigned bytes=8) {
        std::array<unsigned char,8> b{};raw(b.data(),bytes);
        std::uint64_t x=0;
        for (unsigned i=0;i<bytes;++i) x|=std::uint64_t(b[i])<<(i*8);
        return x;
    }
    std::size_t size(std::size_t min_bytes=1) {
        auto n=word();
        if (n>remaining/min_bytes) throw std::runtime_error("invalid array length");
        return n;
    }
    float f32(){return std::bit_cast<float>(std::uint32_t(word(4)));}
    double f64(){return std::bit_cast<double>(word());}
    auto str(){std::string s(size(),'\0');raw(s.data(),s.size());return s;}
    Vector vec(std::size_t n,bool fp16=false) {
        if (n>remaining/(fp16?2:4)) throw std::runtime_error("invalid vector length");
        Vector v(n);
        if (!fp16 && std::endian::native==std::endian::little) raw(v.data(),4*v.size());
        else for (auto& z:v) z=fp16?unhalf(word(2)):f32();
        return v;
    }
    void expect(const std::string& tag){if (str()!=tag) throw std::runtime_error("invalid file kind or version");}
    void done(){if (remaining) throw std::runtime_error("unexpected trailing data");}
};
bool order(const Entry& a,const Entry& b) {
    return std::tie(a.address,a.id,a.sequence,a.deleted)<std::tie(b.address,b.id,b.sequence,b.deleted);
}
std::pair<std::uint64_t,bool> end_of(Prefix p) {
    if (p.length==0) return {0,true};
    const auto span=std::uint64_t(1)<<(64-p.length);
    return {p.bits+span,p.bits>std::numeric_limits<std::uint64_t>::max()-span};
}
void build_cover(Cover& result,const std::vector<std::uint64_t>& addresses,
                 std::size_t lo,std::size_t hi,Prefix p,const Atlas& a,std::size_t cap) {
    if (lo==hi) return;
    auto& node=result.trie[p];node.count=hi-lo;
    if (node.count<=cap || p.length==a.end()) {
        result.cells.push_back(p);
        return;
    }
    while (lo<hi) {
        auto child=Prefix::of(addresses[lo],a.next(p.length));
        auto [right,overflow]=end_of(child);
        auto end=overflow?hi:std::lower_bound(addresses.begin()+lo,addresses.begin()+hi,right)-addresses.begin();
        node.children.push_back(child);
        build_cover(result,addresses,lo,end,child,a,cap);lo=end;
    }
}
}
void Atlas::save(const fs::path& path) const {
    Out out(path);out.str("Graticule atlas 1");
    out.word(dim,4);out.word(branch,4);out.word(depth,4);out.word(chart_bits,4);
    out.word(seed);out.word(reference_size);out.str(model);out.str(revision);
    out.str(preprocessing);out.str(reference_hash);
    for (const auto& level:levels) {
        out.word(level.size());
        for (const auto& c:level) out.vec(c,true);
    }
    out.word(leaves.size());
    for (const auto& l:leaves) {
        out.word(l.axes.size());out.f64(l.residual_sq);out.f64(l.projected_sq);
        for (const auto& axis:l.axes) {
            out.vec(axis.basis,true);
            out.f32(axis.lower);out.f32(axis.upper);out.f32(axis.median);out.f32(axis.left);out.f32(axis.right);
        }
    }
    out.word(reference.size());
    for (const auto& [key,value]:reference) {
        out.word(key.bits);out.word(key.length,4);out.word(value.count);out.f64(value.residual_sq);
    }
    out.word(reference_addresses.size());
    for (auto address:reference_addresses) out.word(address);
    out.vec(rotation);
    for (auto value:{probe.width,probe.candidates,probe.expansion_cap}) out.word(value);
    for (const auto* v:{&probe.center,&probe.scale,&probe.weights,&probe.bias,&probe.output}) {
        out.word(v->size());out.vec(*v);
    }
    out.f32(probe.intercept);out.f32(probe.outside);
    out.word(probe.thresholds.size());
    for (const auto& [r,t]:probe.thresholds) {out.f32(r);out.f32(t);}
    out.word(conformance.size());
    for (const auto& [v,z]:conformance) {out.vec(v);out.word(z);}
    out.done();
}
Atlas Atlas::load(const fs::path& path) {
    In in(path);in.expect("Graticule atlas 1");Atlas a;
    a.dim=in.word(4);a.branch=in.word(4);a.depth=in.word(4);a.chart_bits=in.word(4);
    if (!a.dim||a.dim>32768||a.branch<2||!std::has_single_bit(a.branch)||!a.depth||a.depth>63||
        a.chart_bits>63||a.end()>64) throw std::runtime_error("atlas geometry");
    a.seed=in.word();a.reference_size=in.word();a.model=in.str();a.revision=in.str();
    a.preprocessing=in.str();a.reference_hash=in.str();
    std::size_t count=1;
    for (unsigned level=0;level<a.depth;++level) {
        auto n=in.size(a.dim*2);
        if (count>std::numeric_limits<std::size_t>::max()/a.branch||n!=count*a.branch)
            throw std::runtime_error("centroid count");
        count=n;a.levels.emplace_back();
        for (std::size_t j=0;j<n;++j) a.levels.back().push_back(in.vec(a.dim,true));
    }
    auto nl=in.size(24);
    if (nl!=count) throw std::runtime_error("leaf count");
    a.leaves.resize(nl);
    for (auto& l:a.leaves) {
        auto axes=in.size(a.dim*2+20);l.residual_sq=in.f64();l.projected_sq=in.f64();
        if (axes>a.dim || (!axes&&a.chart_bits)) throw std::runtime_error("chart axis count");
        for (std::size_t j=0;j<axes;++j) {
            Axis ax;ax.basis=in.vec(a.dim,true);
            ax.lower=in.f32();ax.upper=in.f32();ax.median=in.f32();ax.left=in.f32();ax.right=in.f32();
            if (!(ax.lower<=ax.left && ax.left<=ax.median && ax.median<=ax.right && ax.right<=ax.upper))
                throw std::runtime_error("unordered chart cuts");
            l.axes.push_back(std::move(ax));
        }
    }
    for (auto n=in.size(28);n;--n) {
        Prefix key{in.word(),unsigned(in.word(4))};
        a.reference[key]={in.word(),in.f64()};
    }
    if (auto n=in.size(8);n==a.reference_size) {
        a.reference_addresses.reserve(n);
        while (n--) a.reference_addresses.push_back(in.word());
    } else throw std::runtime_error("reference address count");
    if (!std::is_sorted(a.reference_addresses.begin(),a.reference_addresses.end()))
        throw std::runtime_error("reference addresses out of order");
    a.rotation=in.vec(std::size_t(a.dim)*a.dim);
    a.probe.width=in.word();a.probe.candidates=in.word();a.probe.expansion_cap=in.word();
    for (auto* v:{&a.probe.center,&a.probe.scale,&a.probe.weights,&a.probe.bias,&a.probe.output}) *v=in.vec(in.size(4));
    a.probe.intercept=in.f32();a.probe.outside=in.f32();
    for (auto n=in.size(8);n;--n) {
        auto r=in.f32(),t=in.f32();a.probe.thresholds.emplace_back(r,t);
    }
    for (auto n=in.size(a.dim*4+8);n;--n) {
        auto v=in.vec(a.dim);auto z=in.word();a.conformance.emplace_back(std::move(v),z);
    }
    in.done();
    for (const auto& [x,z]:a.conformance)
        if (a.address(x)!=z) throw std::runtime_error("atlas address conformance failed");
    return a;
}

struct Run::CodeMapping {
    std::size_t size, offset, sign_bytes;
    const std::uint8_t* data;
    CodeMapping(const fs::path& path,std::size_t start,std::size_t bytes,std::size_t rows)
        :size(fs::file_size(path)),offset(start),sign_bytes(bytes) {
        if(offset>size || rows>(size-offset)/(sign_bytes+8))
            throw std::runtime_error("truncated mapped codes");
        const auto fd=::open(path.c_str(),O_RDONLY);
        if(fd<0)throw std::system_error(errno,std::generic_category(),"open mapped run");
        auto mapping=::mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        const auto error=errno;
        ::close(fd);
        if(mapping==MAP_FAILED)throw std::system_error(error,std::generic_category(),"map run");
        data=static_cast<const std::uint8_t*>(mapping);
    }
    ~CodeMapping(){::munmap(const_cast<std::uint8_t*>(data),size);}
    CodeMapping(const CodeMapping&)=delete;

    CodeView at(std::size_t i) const {
        const auto* begin=data+offset+i*(sign_bytes+8);
        auto component=[](const std::uint8_t* p){
            std::uint32_t word=0;
            for(unsigned j=0;j<4;++j)word|=std::uint32_t(p[j])<<(8*j);
            return std::bit_cast<float>(word);
        };
        return {{begin,sign_bytes},component(begin+sign_bytes),component(begin+sign_bytes+4)};
    }
};
CodeView Run::code(const Entry& row) const {
    if(!mapped || row.deleted)return row.code.view();
    return mapped->at(&row-entries.data());
}

Run::Run(std::vector<Entry> rows,const Atlas& a):entries(std::move(rows)),footer(a.leaves.size()) {
    if (!std::is_sorted(entries.begin(),entries.end(),order)) std::stable_sort(entries.begin(),entries.end(),order);
    std::size_t start=0;
    for (std::size_t i=0;i<footer.size();++i) {
        auto end=start;
        while (end<entries.size() && a.leaf(entries[end].address)==i) ++end;
        footer[i]={start,end};start=end;
    }
    if (start!=entries.size()) throw std::runtime_error("invalid leaf ID");
}
std::span<const Entry> Run::range(Prefix c) const {
    const auto [end,wrap]=end_of(c);
    const auto compare=[](const Entry& e,std::uint64_t key){return e.address<key;};
    auto lo=entries.begin(),hi=entries.end();
    if (std::has_single_bit(footer.size())) {
        unsigned bits=std::countr_zero(footer.size());
        if (c.length>=bits && bits) {
            auto [start,stop]=footer.at(c.bits>>(64-bits));
            lo+=start;hi=entries.begin()+stop;
        }
    }
    auto begin=std::lower_bound(lo,hi,c.bits,compare);
    auto stop=wrap?hi:std::lower_bound(begin,hi,end,compare);
    return std::span(begin,stop);
}
void Run::save(const fs::path& path,unsigned dim) const {
    Out out(path);out.str("Graticule run 1");out.word(dim,4);out.word(entries.size());
    const std::size_t code_bytes=(dim+7)/8;
    for (const auto& e:entries) out.word(e.address);
    for (const auto& e:entries) out.word(e.id);
    for (const auto& e:entries) out.word(e.sequence);
    for (const auto& e:entries) out.word(e.deleted,1);
    for (const auto& e:entries) {
        if (e.deleted) {
            for (std::size_t j=0;j<code_bytes+8;++j) out.word(0,1);
        } else {
            const auto bits=code(e);
            if (bits.signs.size()!=code_bytes) throw std::runtime_error("code width");
            out.raw(bits.signs);out.f32(bits.norm);out.f32(bits.alignment);
        }
    }
    out.word(footer.size());
    for (const auto& [lo,hi]:footer) {out.word(lo);out.word(hi);}
    out.done();
}
Run Run::load(const fs::path& path,const Atlas& atlas,bool map_codes) {
    constexpr char tag[]="Graticule run 1";
    In in(path);in.expect(tag);
    if (in.word(4)!=atlas.dim) throw std::runtime_error("run dimension");
    const std::size_t bytes=(atlas.dim+7)/8;
    std::vector<Entry> rows(in.size(25+bytes+8));
    for (auto& e:rows)e.address=in.word();
    for (auto& e:rows)e.id=in.word();
    for (auto& e:rows)e.sequence=in.word();
    for (auto& e:rows)e.deleted=in.word(1);
    if (map_codes) in.skip(rows.size()*(bytes+8));
    else for (auto& e:rows) {
        e.code.signs.resize(bytes);
        in.raw(e.code.signs.data(),bytes);e.code.norm=in.f32();e.code.alignment=in.f32();
        if (e.deleted) e.code={};
    }
    if (!std::is_sorted(rows.begin(),rows.end(),order)) throw std::runtime_error("run order");
    Run result(std::move(rows),atlas);
    if (in.size(16)!=result.footer.size()) throw std::runtime_error("footer count");
    for (const auto& [lo,hi]:result.footer)
        if (in.word()!=lo || in.word()!=hi) throw std::runtime_error("invalid read footer");
    in.done();
    if(map_codes)
        result.mapped=std::make_shared<CodeMapping>(path,8+sizeof(tag)-1+4+8+25*result.entries.size(),bytes,result.entries.size());
    return result;
}
std::map<Id,const Entry*> newest(std::span<const Run> runs) {
    std::map<Id,const Entry*> winners;
    for (const auto& run:runs) for (const auto& e:run.entries) {
        auto [where,added]=winners.try_emplace(e.id,&e);
        if (added) continue;
        const auto* previous=where->second;
        if (e.sequence==previous->sequence) {
            if(e.address!=previous->address || e.deleted!=previous->deleted)
                throw std::runtime_error("conflicting versions at the same sequence");
            if(!e.deleted) {
                const auto less=std::less<const Entry*>{};
                auto owner=std::find_if(runs.begin(),runs.end(),[&](const Run& r){
                    const auto data=r.entries.data();
                    return !r.entries.empty()&&!less(previous,data)&&less(previous,data+r.entries.size());
                });
                if(owner==runs.end())throw std::logic_error("version owner not found");
                const auto left=run.code(e),right=owner->code(*previous);
                if(!std::ranges::equal(left.signs,right.signs) ||
                   std::bit_cast<std::uint32_t>(left.norm)!=std::bit_cast<std::uint32_t>(right.norm) ||
                   std::bit_cast<std::uint32_t>(left.alignment)!=std::bit_cast<std::uint32_t>(right.alignment))
                    throw std::runtime_error("conflicting codes at the same sequence");
            }
        }
        if (e.sequence>previous->sequence) where->second=&e;
    }
    return winners;
}
Run merge(std::span<const Run> runs,const Atlas& atlas) {
    const auto winners=newest(runs);
    using Cursor=std::pair<std::size_t,std::size_t>;
    auto after=[&](Cursor a,Cursor b){return order(runs[b.first].entries[b.second],runs[a.first].entries[a.second]);};
    std::priority_queue<Cursor,std::vector<Cursor>,decltype(after)> cursors(after);
    for (std::size_t i=0;i<runs.size();++i) if (!runs[i].entries.empty()) cursors.emplace(i,0);
    std::vector<Entry> output;
    while (!cursors.empty()) {
        auto [i,j]=cursors.top();cursors.pop();
        const auto& entry=runs[i].entries[j];
        if (!entry.deleted && winners.at(entry.id)==&entry) {
            const auto bits=runs[i].code(entry);
            output.push_back({entry.address,entry.sequence,entry.id,
                             {std::vector<std::uint8_t>(bits.signs.begin(),bits.signs.end()),bits.norm,bits.alignment},false});
        }
        if (++j<runs[i].entries.size())cursors.emplace(i,j);
    }
    return Run(std::move(output),atlas);
}
Cover cover(std::vector<std::uint64_t> addresses,const Atlas& atlas,std::size_t cap) {
    if (cap==0) throw std::invalid_argument("cover cannot use zero capacity");
    std::sort(addresses.begin(),addresses.end());
    Cover output;
    build_cover(output,addresses,0,addresses.size(),{},atlas,cap);
    return output;
}
void save_counts(const fs::path& file,std::vector<std::uint64_t> addresses) {
    std::sort(addresses.begin(),addresses.end());
    Out out(file);out.str("Graticule counts 1");
    std::vector<std::pair<std::uint64_t,std::size_t>> unique;
    for(auto address:addresses) {
        if(unique.empty()||unique.back().first!=address)unique.emplace_back(address,1);
        else ++unique.back().second;
    }
    out.word(addresses.size());out.word(unique.size());
    for (auto [address,rows]:unique){out.word(address);out.word(rows);}
    out.done();
}
std::vector<std::uint64_t> read_counts(const fs::path& file) {
    In in(file);in.expect("Graticule counts 1");
    const auto expected=in.word();
    const auto records=in.size(16);
    std::vector<std::uint64_t> addresses;
    for(std::size_t i=0;i<records;++i) {
        const auto key=in.word(),n=in.word();
        if(!n||n>expected-addresses.size()||(!addresses.empty()&&key<=addresses.back()))
            throw std::runtime_error("invalid snapshot counts");
        addresses.insert(addresses.end(),n,key);
    }
    if(addresses.size()!=expected)throw std::runtime_error("snapshot row count mismatch");
    in.done();return addresses;
}
std::vector<Vector> read_matrix(const fs::path& file) {
    In in(file);in.expect("Graticule f32 matrix 1");
    auto d=in.word(4);if (!d||d>32768) throw std::runtime_error("matrix dimension");
    auto n=in.size(4*d);std::vector<Vector> output;output.reserve(n);
    for (std::size_t i=0;i<n;++i) output.push_back(in.vec(d));
    in.done();return output;
}
void write_matrix(const fs::path& file,const std::vector<Vector>& matrix) {
    if (matrix.empty()||matrix.front().empty()) throw std::invalid_argument("matrix is empty");
    Out out(file);out.str("Graticule f32 matrix 1");
    auto d=matrix.front().size();out.word(d,4);out.word(matrix.size());
    for (const auto& row:matrix) {
        if (row.size()!=d) throw std::runtime_error("ragged matrix");
        out.vec(row);
    }
    out.done();
}
std::map<Id,Vector> read_vectors(const fs::path& file,unsigned dim) {
    In in(file);in.expect("Graticule vector rows 1");
    if (in.word(4)!=dim) throw std::runtime_error("vector store dimension");
    std::map<Id,Vector> rows;
    for (auto n=in.size(8+dim*4);n;--n) {
        auto id=in.word();
        if (!rows.try_emplace(id,in.vec(dim)).second) throw std::runtime_error("duplicate vector ID");
    }
    in.done();return rows;
}
namespace {
constexpr char segment_tag[]="Graticule vector segment 1";
constexpr char private_tag[]="Graticule private layout 1";
}
void save_segment(const fs::path& path,unsigned dim,const Samples& rows) {
    Out out(path);
    out.str(segment_tag);out.word(dim,4);out.word(rows.size());
    std::optional<Id> previous;
    for (const auto& [id,vector]:rows) {
        if ((previous && id<=*previous) || vector.size()!=dim)
            throw std::invalid_argument("invalid vector segment row");
        out.word(id);
        previous=id;
    }
    for (const auto& row:rows) out.vec(row.second);
    out.done();
}
VectorSegment::VectorSegment(const fs::path& path,unsigned dim):fd_(-1),dim_(dim) {
    In in(path);
    in.expect(segment_tag);
    if (in.word(4)!=dim_) throw std::runtime_error("invalid segment dimension");
    ids_.resize(in.size(sizeof(Id)+sizeof(float)*dim_));
    for (auto& id:ids_) id=in.word();
    if (!std::ranges::is_sorted(ids_) || std::adjacent_find(ids_.begin(),ids_.end())!=ids_.end())
        throw std::runtime_error("invalid segment IDs");
    offset_=8+sizeof(segment_tag)-1+4+8+sizeof(Id)*ids_.size();
    in.skip(ids_.size()*dim_*sizeof(float));
    in.done();
    fd_=::open(path.c_str(),O_RDONLY|O_CLOEXEC);
    if (fd_<0) throw std::system_error(errno,std::generic_category(),"open vector segment");
}
VectorSegment::~VectorSegment() { ::close(fd_); }
bool VectorSegment::contains(Id id) const {
    return std::ranges::binary_search(ids_,id);
}
Vector VectorSegment::row(Id id) const {
    const auto it=std::ranges::lower_bound(ids_,id);
    if (it==ids_.end() || *it!=id) throw std::out_of_range("ID missing from vector segment");
    Vector output(dim_);
    const auto bytes=dim_*sizeof(float);
    const auto offset=offset_+(it-ids_.begin())*bytes;
    auto* dest=reinterpret_cast<unsigned char*>(output.data());
    for (std::size_t n=0;n<bytes;) {
        const auto got=::pread(fd_,dest+n,bytes-n,offset+n);
        if (got<0 && errno==EINTR) continue;
        if (got<0) throw std::system_error(errno,std::generic_category(),"read vector segment");
        if (!got) throw std::runtime_error("truncated vector segment data");
        n+=got;
    }
    if constexpr (std::endian::native!=std::endian::little) {
        for (std::size_t i=0;i<dim_;++i) std::reverse(dest+4*i,dest+4*i+4);
    }
    return output;
}
void save_private(const fs::path& path,const Atlas& atlas,const Index& layout,std::size_t capacity,
                  double theta,std::uint64_t seed) {
    Out out(path);
    out.str(private_tag);out.word(atlas.dim,4);out.word(capacity);out.f64(theta);out.word(seed);
    out.word(layout.cells.size());
    for (const auto& cell:layout.cells) {
        out.word(cell.private_cell.has_value(),1);
        if (cell.private_cell) {
            out.word(cell.private_cell->first);out.word(cell.private_cell->second);
        }
        out.vec(cell.centroid);
        out.word(cell.postings.size());
        for (const auto& row:cell.postings) {out.word(row.id);out.word(row.address);}
    }
    out.done();
}
Index load_private(const fs::path& path,const Atlas& atlas) {
    In in(path);
    in.expect(private_tag);
    const auto dim=in.word(4), cap=in.word();
    const auto theta=in.f64();
    in.word(); // Fitting seed, recorded so the published version is reproducible.
    if (dim!=atlas.dim || !cap || !std::isfinite(theta) || theta<0)
        throw std::runtime_error("invalid private layout parameters");
    Index layout;
    layout.public_anchors=atlas.levels.back();
    layout.anchor_bits=atlas.tree_bits();
    const auto count=in.size(1+4*dim+8);
    layout.cells.reserve(count);
    std::size_t private_rows=0;
    std::set<std::pair<std::size_t,std::size_t>> labels;
    for (std::size_t i=0;i<count;++i) {
        Cell cell;
        const auto kind=in.word(1);
        if (kind>1) throw std::runtime_error("invalid private layout cell");
        if (kind) {
            const auto leaf=in.word(), cluster=in.word();
            if (leaf>=atlas.leaves.size() || !labels.emplace(leaf,cluster).second)
                throw std::runtime_error("invalid private cell ID");
            cell.private_cell=std::pair(leaf,cluster);
        }
        cell.centroid=in.vec(dim);
        if (!std::ranges::all_of(cell.centroid,[](float x){return std::isfinite(x);}))
            throw std::runtime_error("invalid private layout centroid");
        cell.anchor=Vector(dim);
        const auto size=in.size(16);
        if (!size) throw std::runtime_error("empty private layout cell");
        cell.postings.resize(size);
        for (auto& row:cell.postings) {
            row.id=in.word();
            row.address=in.word();
            if (cell.private_cell && cell.private_cell->first!=atlas.leaf(row.address))
                throw std::runtime_error("private layout row outside its leaf");
        }
        if (cell.private_cell) private_rows+=size;
        layout.assigned+=size;
        layout.cells.push_back(std::move(cell));
    }
    in.done();
    if (layout.assigned) layout.private_share=double(private_rows)/layout.assigned;
    return layout;
}
std::map<Id,Vector> visible_vectors(std::span<const Run> runs,const std::map<Id,Vector>& vectors) {
    std::map<Id,Vector> result;
    for (auto [k,v]:newest(runs)) if (!v->deleted) result.emplace(k,vectors.at(k));
    return result;
}
std::size_t process_write_bytes() {
#if defined(__linux__)
    std::ifstream f("/proc/self/io");
    std::string key;std::size_t n;
    while (f>>key>>n) if (key=="write_bytes:") return n;
    throw std::runtime_error("process write counter unavailable");
#else
    throw std::runtime_error("interchange I/O accounting requires Linux /proc/self/io");
#endif
}
}
