#include "graticule/collection.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

using namespace graticule;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (false)

namespace {
template<class Work>
pid_t start_child(Work work) {
    const auto pid=::fork();
    if (pid<0) throw std::runtime_error("fork failed");
    if (pid) return pid;
    try {
        work();
        ::_exit(0);
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        ::_exit(1);
    }
}
void expect_exit(pid_t child,int expected) {
    int status;
    CHECK(::waitpid(child,&status,0)==child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status)==expected);
}
template<class Action>
void rejected(Action action) {
    try {
        action();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected invalid operation to be rejected");
}
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    const auto base=fs::absolute(argv[1]);
    fs::create_directories(base);
    std::string scratch=(base/"collection-XXXXXX").string();
    if (!::mkdtemp(scratch.data())) throw std::runtime_error("create collection test directory");
    const fs::path root=scratch, store=root/"store";
    const std::string hash(64,'a');
    std::mt19937 rng(63017);
    std::normal_distribution<float> normal;
    std::vector<Vector> rows(128,Vector(16));
    for (auto& vector:rows) {
        for (auto& value:vector) value=normal(rng);
        vector=unit(std::move(vector));
    }
    const auto atlas=fit_atlas(rows,4,2,4,16,11,false);
    const auto open=[&]{return CollectionSnapshot::open(store,atlas,hash);};
    const auto create=[&](const CommitObserver& observe={}) {
        Samples initial;
        for (std::size_t i=0;i<96;++i) initial.emplace_back(i,rows[i]);
        return create_collection(store,atlas,hash,initial,observe);
    };
    const auto mutate=[&](const std::vector<Mutation>& delta,const CommitObserver& observe={}) {
        return mutate_collection(store,atlas,hash,delta,observe);
    };
    const auto recover=[&]{return recover_collection(store,atlas,hash);};
    const auto search=[&](const CollectionSnapshot& s) {
        return s.query(atlas,s.layout(atlas,5),rows[95],10,s.latest().size(),std::nullopt,-1).ids;
    };
    const auto crash_at=[](CommitPoint expected) {
        return [expected](CommitPoint point){if (point==expected) ::_exit(86);};
    };

    expect_exit(start_child([&]{create(crash_at(CommitPoint::staged));}),86);
    CHECK(!fs::exists(store/"CURRENT"));
    CHECK(create().generation==1);
    const auto old=open();
    const auto old_result=search(old);
    CHECK(old.latest().size()==96);
    rejected([&]{CollectionSnapshot::open(store,atlas,std::string(64,'b'));});
    rejected([&]{mutate({{95,rows[100]},{95,std::nullopt}});});
    rejected([&]{mutate({{1000,std::nullopt}});});

    const std::vector<Mutation> delta{{95,rows[100]},{94,std::nullopt},{100,rows[101]}};
    expect_exit(start_child([&]{mutate(delta,crash_at(CommitPoint::staged));}),86);
    CHECK(open().generation()==1);
    CHECK(search(open())==old_result);
    CHECK(recover()==4);
    CHECK(!fs::exists(store/"2.run"));
    expect_exit(start_child([&]{mutate(delta,crash_at(CommitPoint::published));}),86);
    const auto updated=open();
    CHECK(updated.generation()==2);
    CHECK(updated.latest().at(94)->deleted);
    CHECK(updated.vector(95)==rows[100] && updated.vector(100)==rows[101]);
    CHECK(old.vector(95)==rows[95]);
    rejected([&]{updated.vector(94);});
    const auto result=search(updated);
    CHECK(result!=old_result);
    std::map<Id,Vector> truth;
    for (const auto& [id,row]:updated.latest()) if (!row->deleted) truth.emplace(id,updated.vector(id));
    CHECK(result==exact(rows[95],truth,10));

    const auto private_zero=refine_collection(store,atlas,hash,5,0,10,false);
    CHECK(private_zero.private_share==0 && private_zero.generation==3);
    const auto private_split=refine_collection(store,atlas,hash,2,100,10,false);
    CHECK(private_split.generation==4 && private_split.private_share>0);
    CHECK(private_split.private_bytes==fs::file_size(store/"4.private"));
    const auto refined=open();
    CHECK(refined.private_version()==4);
    const auto search_private=[&](const CollectionSnapshot& s) {
        return s.query_private(atlas,rows[95],10,96,1000,-1).ids;
    };
    CHECK(search_private(refined)==result);
    CHECK(search(refined)==result);

    const auto before=Run::load(store/"2.run",atlas);
    CHECK(compact_collection(store,atlas,hash).generation==5);
    CHECK(recover()>=2);
    CHECK(!fs::exists(store/"2.run"));
    const auto compacted=Run::load(store/"5.run",atlas);
    CHECK(compacted.entries.size()==truth.size());
    CHECK(std::ranges::none_of(compacted.entries,[](const Entry& e){return e.deleted;}));
    for (const auto& e:before.entries) {
        if (e.deleted) continue;
        const auto kept=std::ranges::find(compacted.entries,e.id,&Entry::id);
        CHECK(kept!=compacted.entries.end() && kept->code==e.code);
    }
    const auto compact=open();
    CHECK(compact.private_version()==4 && search_private(compact)==result && search(compact)==result);
    CHECK(search(old)==old_result && search(updated)==result && search_private(refined)==result);

    CHECK(mutate({{94,rows[102]}}).generation==6);
    const auto restored=open();
    CHECK(restored.private_version()==0 && restored.vector(94)==rows[102]);
    CHECK(recover()>0 && !fs::exists(store/"4.private"));
    CHECK(search_private(refined)==result);
    const auto writer1=start_child([&]{mutate({{102,rows[103]}});});
    const auto writer2=start_child([&]{mutate({{103,rows[104]}});});
    expect_exit(writer1,0);
    expect_exit(writer2,0);
    const auto both=open();
    CHECK(both.generation()==8 && both.vector(102)==rows[103] && both.vector(103)==rows[104]);

    std::vector<Mutation> remove;
    for (const auto& [id,record]:both.latest()) if (!record->deleted) remove.push_back({id,std::nullopt});
    CHECK(mutate(remove).generation==9);
    CHECK(search(open()).empty());
    CHECK(compact_collection(store,atlas,hash).generation==10);
    CHECK(recover()>0);
    CHECK(!fs::exists(store/"1.vectors") && !fs::exists(store/"2.vectors"));
    CHECK(open().latest().empty() && old.vector(0)==rows[0]);

    const auto unrelated=root/"unrelated";
    fs::create_directory(unrelated);
    std::ofstream(unrelated/"7.run")<<"keep";
    rejected([&]{create_collection(unrelated,atlas,hash,{});});
    CHECK(fs::exists(unrelated/"7.run"));
    fs::remove_all(root);
    std::cout<<"Collection publication, stale-reader, refinement, and compaction checks passed\n";
}
