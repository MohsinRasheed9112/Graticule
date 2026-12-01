#include "graticule/graticule.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace graticule;
#define CHECK(cond) do {if (!(cond)) throw std::runtime_error(#cond);} while(false)

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    fs::path tmp=argv[1];fs::create_directories(tmp);
    std::mt19937 seed(729);std::normal_distribution<float> rng;
    std::vector<Vector> x(384,Vector(24));
    for (auto& v:x) {for (auto& t:v)t=rng(seed);v=unit(std::move(v));}
    const auto a=fit_atlas(x,8,2,4,16,37,false);
    a.save(tmp/"atlas");const auto atlas=Atlas::load(tmp/"atlas");
    auto bits=[](float f){return std::bit_cast<std::uint32_t>(f);};
    std::vector<Entry> entries;
    std::map<Id,Vector> vectors;
    for (std::size_t j=0;j<x.size();++j) {
        const auto& row=x[j];
        CHECK(bits(dot(row,x[0],Kernel::scalar))==bits(dot(row,x[0])));
        auto address=atlas.address(row,Kernel::scalar);
        CHECK(address==a.address(row));
        const auto& anchor=a.levels.back()[a.leaf(address)];
        auto l=encode(row,anchor,a.rotation,Kernel::scalar),r=encode(row,anchor,a.rotation);
        CHECK(l.signs==r.signs);
        CHECK(bits(l.norm)==bits(r.norm)&&bits(l.alignment)==bits(r.alignment));
        entries.push_back({address,0,j,l,false});vectors.emplace(j,row);
        const auto estimate_pair=estimate(l,x.front(),anchor,a.rotation,-1);
        CHECK(std::abs(estimate_pair.score-dot(row,x.front()))<=estimate_pair.error+1e-6f);
    }
    for (unsigned i=0;i<=std::numeric_limits<std::uint16_t>::max();++i) {
        if (std::isnan(unhalf(i))) continue;
        CHECK(half(unhalf(i))==i);
    }
    for (const auto& leaf:atlas.leaves) for (const auto& axis:leaf.axes) {
        for (float z:{axis.lower,axis.left,axis.median,axis.right,axis.upper}) {
            for (unsigned j=1;j<8;++j) {
                auto child=axis.split(z,j+1),parent=axis.split(z,j);
                CHECK(child>>1==parent);
                const auto [lo,hi]=axis.interval(parent,j);
                const auto [cl,ch]=axis.interval(child,j+1);
                CHECK(lo<=cl&&ch<=hi&&cl<=z&&z<=ch);
            }
        }
    }
    std::vector<Run> runs;
    for (unsigned j=0;j<6;++j) {
        std::vector<Entry> rows;
        for(std::size_t i=j;i<entries.size();i+=6)rows.push_back(entries[i]);
        runs.emplace_back(std::move(rows),a);
    }
    auto dead=entries[5];dead.deleted=true;dead.sequence=1;
    auto updated=entries[3];updated.address=entries[2].address;updated.code=entries[2].code;updated.sequence=2;
    vectors[updated.id]=x[2];
    runs.emplace_back(std::vector{dead,updated},a);
    auto merged=merge(runs,a);merged.save(tmp/"merged",a.dim);
    auto disk=Run::load(tmp/"merged",a);
    auto mapped=Run::load(tmp/"merged",a,true);
    CHECK(disk.entries.size()==entries.size()-1);
    auto winners=newest(runs);
    std::vector<std::uint64_t> addresses;
    for (const auto& e:disk.entries) {
        CHECK(!e.deleted&&e.id!=dead.id);
        CHECK(e.code==winners.at(e.id)->code);
        addresses.push_back(e.address);
    }
    auto file_content=[&]{
        std::ifstream f(tmp/"merged",std::ios::binary);return std::string(std::istreambuf_iterator<char>(f),{});
    };
    const auto before=file_content();
    mapped.save(tmp/"resaved",a.dim);
    std::ifstream resaved_file(tmp/"resaved",std::ios::binary);
    CHECK(std::string(std::istreambuf_iterator<char>(resaved_file),{})==before);
    std::vector<Run> mapped_inputs;
    for(std::size_t j=0;j<runs.size();++j) {
        auto name=tmp/("mapped-"+std::to_string(j));
        runs[j].save(name,a.dim);
        mapped_inputs.push_back(Run::load(name,a,true));
    }
    auto mapped_merge=merge(mapped_inputs,a);
    for(std::size_t j=0;j<merged.entries.size();++j)
        CHECK(mapped_merge.entries[j].code==merged.entries[j].code);
    auto layout=cover(addresses,a,10),deeper=cover(addresses,a,2);
    CHECK(file_content()==before);
    save_counts(tmp/"counts",addresses);
    CHECK(read_counts(tmp/"counts")==addresses);
    CHECK(deeper.cells.size()>=layout.cells.size());
    CHECK(cover({},a,3).cells.empty());
    CHECK(cover({addresses.front()},a,3).cells==std::vector{Prefix{}});
    CHECK(cover(std::vector<std::uint64_t>(100,addresses.front()),a,3).cells.front().length==a.end());
    CHECK(std::is_sorted(layout.cells.begin(),layout.cells.end()));
    std::size_t partition=0;
    for (auto c:layout.cells) {
        const auto located=disk.range(c);
        auto expected=std::count_if(disk.entries.begin(),disk.entries.end(),[&](const auto& e){return c.contains(e.address);});
        CHECK(located.size()==static_cast<std::size_t>(expected));
        CHECK(located.size()==layout.trie.at(c).count);
        CHECK(std::all_of(located.begin(),located.end(),[&](const auto& e){return c.contains(e.address);}));
        partition+=located.size();
    }
    CHECK(partition==addresses.size());
    std::reverse(addresses.begin(),addresses.end());
    CHECK(cover(addresses,a,10).cells==layout.cells);
    std::size_t adds=0;
    for (std::size_t j=0;j<6;++j) adds+=runs[j].entries.size();
    CHECK(adds==entries.size());
    auto flat=visible_vectors(runs,vectors);
    for (std::size_t q=20;q<60;++q) {
        const auto left=search(a,runs,layout,x[q],vectors,10,200,std::nullopt,-1);
        const auto right=search(a,std::span(&disk,1),layout,x[q],vectors,10,200,std::nullopt,-1);
        CHECK(left.ids==right.ids);
        const auto from_mapped=search(a,mapped_inputs,layout,x[q],vectors,10,200,std::nullopt,-1);
        CHECK(left.ids==from_mapped.ids);
        auto all=search(a,std::span(&disk,1),layout,x[q],vectors,10,entries.size(),std::nullopt,-1);
        CHECK(exact(x[q],flat,10)==all.ids);
        std::vector<std::pair<float,Id>> naive;
        for (const auto& [id,row]:flat) {
            auto score=std::inner_product(row.begin(),row.end(),x[q].begin(),0.0);
            naive.emplace_back(-float(score),id);
        }
        std::sort(naive.begin(),naive.end());
        for(unsigned j=0;j<10;++j) CHECK(all.ids[j]==naive[j].second);
    }
    auto m=softmax(Vector{20,20,-20});
    CHECK(std::abs(std::accumulate(m.begin(),m.end(),0.0)-1)<1e-12);
    auto y=labels(std::array<Id,4>{1,2,3,4},{{1,3},{2}});
    CHECK(y==std::vector<double>({0.5,0.25,0.25}));
    auto tau=monotone_thresholds({{0.1,0.5},{0.5,0.7},{0.7,0.91},{1,1}},std::array{0.6,0.8,0.95});
    CHECK(tau==std::vector<double>({0.5,0.7,1}));
    CHECK(refine(28,10,0.1,0.25,0.5));
    CHECK(!refine(10,10,0.1,0.25,0.5));
    CHECK(!refine(28,10,0.125,0.25,0.5));
    CHECK(!refine(28,10,0,0,0.5));
    CHECK(first_percentile({0.2,0.5,0.9})==0.2);
    std::cout<<"Graticule core checks passed\n";
}
