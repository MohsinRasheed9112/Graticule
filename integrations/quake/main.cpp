#include "graticule/graticule.hpp"
#include "quake_index.h"
#include "partition_manager.h"
#include "dynamic_inverted_list.h"
#include "index_partition.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>

using namespace graticule;
static Tensor matrix_tensor(const fs::path& path) {
    auto d=read_matrix(path);
    if (d.empty()) throw std::invalid_argument("Quake expects nonempty matrix input");
    auto t=torch::empty({std::int64_t(d.size()),std::int64_t(d[0].size())},torch::kFloat32);
    auto* out=t.data_ptr<float>();
    for(const auto& row:d)out=std::copy(row.begin(),row.end(),out);
    return t;
}
int main(int argc,char** argv) {
    try {
        if(argc!=7)throw std::invalid_argument("base append validation nlist nprobe output");
        at::set_num_threads(32);omp_set_num_threads(32);
        torch::manual_seed(46017);
        auto a=matrix_tensor(argv[1]),b=matrix_tensor(argv[2]),q=matrix_tensor(argv[3]);
        if(a.size(1)!=b.size(1)||a.size(1)!=q.size(1)) throw std::runtime_error("dimension mismatch");
        auto params=std::make_shared<IndexBuildParams>();
        params->dimension=a.size(1);params->nlist=std::stoi(argv[4]);params->metric="ip";params->num_workers=32;
        QuakeIndex index;
        index.build(a,torch::arange(a.size(0),torch::kLong),params);
        const auto policy=std::make_shared<MaintenancePolicyParams>();
        if (q.size(0)<policy->window_size)
            throw std::invalid_argument("Quake validation workload must fill the default maintenance window");
        index.initialize_maintenance_policy(policy);
        auto search=std::make_shared<SearchParams>(); search->nprobe=std::stoi(argv[5]);search->k=10;search->track_hits=true;
        if (search->nprobe<=0 || search->nprobe>params->nlist)
            throw std::invalid_argument("Quake nprobe must be within the number of build partitions");
        for(std::int64_t i=0;i<q.size(0);++i)index.search(q.slice(0,i,i+1),search);
        index.add(b,torch::arange(a.size(0),a.size(0)+b.size(0),torch::kLong));
        for(std::int64_t i=0;i<q.size(0);++i)index.search(q.slice(0,i,i+1),search);
        auto start=std::chrono::steady_clock::now();
        const auto maintenance=index.maintenance();
        const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        auto ids=std::get<0>(index.partition_manager_->get_partition_ids().sort()).contiguous();
        auto anchors=index.parent_->get(ids).contiguous();
        std::ofstream out(argv[6]);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out<<std::setprecision(9)<<ids.size(0)<<'\t'<<a.size(1)<<'\n';
        for(std::int64_t i=0;i<ids.size(0);++i) {
            auto p=index.partition_manager_->partition_store_->get_partition(ids.data_ptr<std::int64_t>()[i]);
            auto center=anchors[i].data_ptr<float>();
            out<<p->num_vectors_;
            for(std::int64_t j=0;j<a.size(1);++j)out<<'\t'<<center[j];
            for(std::int64_t j=0;j<p->num_vectors_;++j)out<<'\t'<<p->ids_[j];
            out<<'\n';
        }
        out.close();
        std::cout<<std::setprecision(12)<<"M\tmaintenance_seconds\t"<<elapsed<<'\n'
            <<"M\tmaintenance_window\t"<<policy->window_size<<'\n'
            <<"M\tmaintenance_splits\t"<<maintenance->n_splits<<'\n'
            <<"M\tmaintenance_deletes\t"<<maintenance->n_deletes<<'\n';
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';return 1;
    }
}
