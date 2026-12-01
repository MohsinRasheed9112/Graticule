#include "graticule/graticule.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>

namespace graticule {
namespace {
using Scored = std::pair<float,Id>;
bool better(const Scored& a,const Scored& b) {return a.first>b.first || (a.first==b.first && a.second<b.second);}
}
float Probe::logit(std::span<const float> x) const {
    if (width==0) return x.front();
    if (center.size()!=x.size() || scale.size()!=x.size() || bias.size()!=width ||
        output.size()!=width || weights.size()!=width*x.size()) throw std::runtime_error("probe weights shape");
    float result=intercept;
    for (std::size_t i=0;i<width;++i) {
        float h=bias[i];
        for (std::size_t j=0;j<x.size();++j) h+=weights[i*x.size()+j]*(x[j]-center[j])/scale[j];
        result+=output[i]*std::max(0.0f,h);
    }
    return result;
}
std::vector<double> softmax(std::span<const float> logits) {
    if (logits.empty()) throw std::invalid_argument("softmax has no classes");
    auto maximum=*std::max_element(logits.begin(),logits.end());
    double sum=0;
    std::vector<double> output;
    for (auto x:logits) {output.push_back(std::exp(double(x)-maximum));sum+=output.back();}
    for (auto& x:output) x/=sum;
    return output;
}
std::vector<double> labels(std::span<const Id> truth,const std::vector<std::vector<Id>>& cells) {
    std::map<Id,std::size_t> owners;
    for (std::size_t j=0;j<cells.size();++j) for (auto id:cells[j])
        if (!owners.try_emplace(id,j).second) throw std::invalid_argument("cells overlap");
    std::vector<double> result(cells.size()+1);
    if (truth.empty()) {result.back()=1;return result;}
    for (auto id:truth) {
        auto where=owners.find(id);++result[where==owners.end()?cells.size():where->second];
    }
    for (auto& v:result) v/=truth.size();
    return result;
}
std::vector<double> monotone_thresholds(const std::vector<std::pair<double,double>>& observations,
                                       std::span<const double> targets) {
    std::vector<double> output;
    if (!std::is_sorted(targets.begin(),targets.end())) throw std::invalid_argument("order targets before calibration");
    for (double target:targets) {
        double best=std::numeric_limits<double>::infinity();
        for (const auto& [threshold,recall]:observations)
            if (recall>=target) best=std::min(best,threshold);
        output.push_back(best);
    }
    return output;
}
std::vector<Id> exact(std::span<const float> q,const std::map<Id,Vector>& vectors,std::size_t k) {
    std::vector<Scored> scores;
    for (const auto& [id,x]:vectors) scores.emplace_back(dot(q,x),id);
    auto end=scores.begin()+std::min(k,scores.size());
    std::partial_sort(scores.begin(),end,scores.end(),better);
    std::vector<Id> output;
    for (auto it=scores.begin();it!=end;++it) output.push_back(it->second);
    return output;
}
std::array<float,7> features(const Atlas& a,const Cover& c,Prefix cell,std::span<const float> q,std::size_t k) {
    const auto n=c.trie.at(cell).count, total=c.trie.at(Prefix{}).count;
    const auto lo=std::lower_bound(a.reference_addresses.begin(),a.reference_addresses.end(),cell.bits);
    auto hi=std::partition_point(lo,a.reference_addresses.end(),[&](auto x){return cell.contains(x);});
    const auto ref=hi-lo;
    Prefix parent=cell;
    auto it=a.reference.find(parent);
    while (it==a.reference.end() && parent.length) {
        auto step=parent.length<=a.tree_bits()?a.step():1;
        parent=Prefix::of(cell.bits,parent.length-step);it=a.reference.find(parent);
    }
    const double spread=it==a.reference.end()||!it->second.count?0:
        std::sqrt(it->second.residual_sq/it->second.count);
    return {dot(q,a.representative(cell)),float(cell.length),float(spread),float(std::log(double(n))),
        float(std::log(double(total))),float((double(n)/total)/((ref+0.5)/(a.reference_size+0.5))),float(k)};
}
std::vector<Prefix> candidates(const Atlas& a,const Cover& c,std::span<const float> q,std::size_t limit) {
    using Candidate=std::pair<float,Prefix>;
    const auto lower=[](const Candidate& x,const Candidate& y){
        return x.first<y.first || (x.first==y.first && x.second>y.second);
    };
    std::priority_queue<Candidate,std::vector<Candidate>,decltype(lower)> frontier(lower);
    std::vector<Prefix> out;
    if (!c.trie.empty()) frontier.emplace(0,Prefix{});
    while (!frontier.empty() && out.size()<limit) {
        auto [_,p]=frontier.top();frontier.pop();
        const auto& node=c.trie.at(p);
        if (node.children.empty()) out.push_back(p);
        else for (auto child:node.children) frontier.emplace(dot(q,a.representative(child)),child);
    }
    return out;
}
std::pair<Vector,float> prepare_query(std::span<const float> q,std::span<const float> rotation) {
    auto d=q.size();Vector qr(d);
    for (std::size_t j=0;j<d;++j) qr[j]=dot(rotation.subspan(j*d,d),q);
    return {std::move(qr),std::sqrt(dot(q,q))};
}
Estimate score_code(CodeView code,std::span<const float> qr,float qnorm,float base,float epsilon) {
    if (!code.norm) return {base,0};
    if (!(code.alignment>0)) return {base,2*code.norm*qnorm};
    const float inverse=1/std::sqrt(float(qr.size()));
    float score=0;
    for (std::size_t j=0;j<qr.size();++j)
        score+=code.signs[j/8]&(1U<<(j%8))?qr[j]:-qr[j];
    score=base+code.norm*(score*inverse)/code.alignment;
    const float alignment=std::min(code.alignment,1.0f);
    const float bound=code.norm*qnorm*std::sqrt(std::max(0.0f,1-alignment*alignment))/alignment;
    const float factor=epsilon<0||qr.size()<3?1.0f:std::min(1.0f,epsilon/std::sqrt(float(qr.size()-1)));
    const float rounding=(float(qr.size())+12)*std::numeric_limits<float>::epsilon()*(std::abs(score)+code.norm+1);
    return {score,bound*factor+rounding};
}
SearchResult search(const Atlas& a,std::span<const Run> runs,const Cover& c,std::span<const float> q,
                    const VectorLookup& vecs,std::size_t k,std::size_t budget,
                    std::optional<float> tau,float epsilon,const std::map<Id,const Entry*>* snapshot) {
    if (q.size()!=a.dim || !k) throw std::invalid_argument("invalid query");
    SearchResult r;
    if (c.cells.empty() || !budget) return r;
    const auto local=snapshot?std::map<Id,const Entry*>{}:newest(runs);
    const auto& current=snapshot?*snapshot:local;
    auto ordered=c.cells;
    std::vector<double> mass;
    if (tau) {
        auto limit=std::max<std::size_t>(1,a.probe.candidates);
        for (;;) {
            ordered=candidates(a,c,q,limit);
            Vector logits;
            for (auto cell:ordered) logits.push_back(a.probe.logit(features(a,c,cell,q,k)));
            logits.push_back(a.probe.outside);
            mass=softmax(logits);
            if (1-mass.back()>=*tau || ordered.size()==c.cells.size()||r.expansions>=a.probe.expansion_cap) break;
            limit=std::min(c.cells.size(),limit*2);++r.expansions;
        }
        std::vector<std::pair<double,Prefix>> ranked;
        for (std::size_t j=0;j<ordered.size();++j) ranked.emplace_back(-mass[j],ordered[j]);
        std::sort(ranked.begin(),ranked.end());
        for (std::size_t j=0;j<ordered.size();++j) {mass[j]=-ranked[j].first;ordered[j]=ranked[j].second;}
    } else {
        std::vector<std::pair<float,Prefix>> ranked;
        for (auto cell:ordered) ranked.emplace_back(-dot(q,a.representative(cell)),cell);
        std::sort(ranked.begin(),ranked.end());
        for (std::size_t j=0;j<ordered.size();++j) ordered[j]=ranked[j].second;
    }
    auto [rotated,qnorm]=prepare_query(q,a.rotation);
    std::vector<Scored> partial;
    std::map<std::size_t,float> bases;
    std::vector<std::pair<Id,Estimate>> estimates;
    for (std::size_t j=0;j<ordered.size();++j) {
        for (const auto& run:runs) {
            auto range=run.range(ordered[j]);
            if (!range.empty()) ++r.ranges;
            for (const auto& row:range) {
                if (row.deleted || current.at(row.id)!=&row) continue;
                const auto leaf=a.leaf(row.address);
                auto [where,fresh]=bases.try_emplace(leaf);
                if (fresh) where->second=dot(q,a.levels.back().at(leaf));
                estimates.emplace_back(row.id,score_code(run.code(row),rotated,qnorm,where->second,epsilon));
                r.scanned_ids.push_back(row.id);
            }
        }
        if (tau) r.predicted_mass+=mass[j];
        if (r.scanned_ids.size()>=budget || (tau && r.predicted_mass>=*tau)) break;
    }
    std::vector<float> lower;
    for (const auto& [id,e]:estimates) lower.push_back(e.score-e.error);
    float cutoff=-std::numeric_limits<float>::infinity();
    if (lower.size()>=k) {
        auto nth=lower.begin()+k-1;
        std::nth_element(lower.begin(),nth,lower.end(),std::greater<>());
        cutoff=*nth;
    }
    for (const auto& [id,e]:estimates) {
        if (e.score+e.error<cutoff) continue;
        partial.emplace_back(dot(q,vecs(id)),id);++r.reranked;
    }
    auto stop=partial.begin()+std::min(k,partial.size());
    std::partial_sort(partial.begin(),stop,partial.end(),better);
    for (auto p=partial.begin();p!=stop;++p) r.ids.push_back(p->second);
    return r;
}
}
