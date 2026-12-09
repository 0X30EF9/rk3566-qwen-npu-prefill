#include "ggml.h"
#include "npu_ffn.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
int env_int(const char *key, int lo, int hi, int initial) {
    const char *v=std::getenv(key);
    if (!v) return initial;
    char *end=nullptr;
    long n=std::strtol(v,&end,10);
    if(end==v || *end || n<lo || n>hi) {
        std::fprintf(stderr,"FFN_NPU_ERROR invalid %s: %s\n",key,v);
        std::abort();
    }
    return int(n);
}
struct Measure {
    int calls=0, hits=0;
    double ms=0, setup=0, create=0, shape=0, convert=0, sync=0, kernel=0;
};
struct State {
    int layers=env_int("TSPI_FFN_LAYERS",0,28,1);
    int min_rows=env_int("TSPI_FFN_MIN_ROWS",2,128,64);
    std::string ops=std::getenv("TSPI_FFN_OPS")?std::getenv("TSPI_FFN_OPS"):"gate,up,down";
    bool verify=env_int("TSPI_FFN_VERIFY",0,1,0)!=0;
    bool verify_all_rows=env_int("TSPI_FFN_VERIFY_ALL_ROWS",0,1,0)!=0;
    std::mutex mu;
    int npu_graphs=0, small_cpu_graphs=0, unexpected_cpu_graphs=0;
    size_t reserved=0;
    std::map<std::pair<int,int>,Measure> measured;
    std::set<std::string> rknn_operations, checked_weights;
    std::set<std::pair<std::string,int>> checked_rows;
    ~State() {
        if(!(npu_graphs || small_cpu_graphs || unexpected_cpu_graphs)) return;
        std::fprintf(stderr,"FFN_NPU_GRAPH layers=%d ops=%s min_rows=%d npu_graph_builds=%d cpu_small_graph_builds=%d cpu_unexpected_graph_builds=%d distinct_executed_weights=%zu reserved_mib=%.3f\n",
                     layers,ops.c_str(),min_rows,npu_graphs,small_cpu_graphs,unexpected_cpu_graphs,rknn_operations.size(),reserved/1048576.0);
        for(const auto& [rows,v]:measured) {
            std::fprintf(stderr,"FFN_NPU_CALLS m=%d calls=%d cache_hits=%d total_ms=%.3f setup_ms=%.3f convert_ms=%.3f sync_ms=%.3f kernel_ms=%.3f hardware_rows=%d create_ms=%.3f shape_ms=%.3f\n",
                         rows.first,v.calls,v.hits,v.ms,v.setup,v.convert,v.sync,v.kernel,rows.second,v.create,v.shape);
        }
    }
    bool selected(const char * name) const {
        if(std::strncmp(name,"blk.",4)!=0) return false;
        char *rest=nullptr;
        long layer=std::strtol(name+4,&rest,10);
        if(rest==name+4 || layer<0 || layer>=layers || std::strncmp(rest,".ffn_",5)!=0) return false;
        rest+=5;
        const char * op=nullptr;
        if(std::strcmp(rest,"gate.weight")==0) op="gate";
        else if(std::strcmp(rest,"up.weight")==0) op="up";
        else if(std::strcmp(rest,"down.weight")==0) op="down";
        return op && (","+ops+",").find(std::string(",")+op+",")!=std::string::npos;
    }
};
State & state() {static State s; return s;}
[[noreturn]] void fail(const char *why,const char *weight=nullptr,int m=0) {
    std::fprintf(stderr,"FFN_NPU_ERROR %s weight=%s M=%d\n",why,weight?weight:"-",m);
    std::abort();
}
void compare_reference(const ggml_tensor *w,const float *x,const float *y,int m,bool guard) {
    const int k=int(w->ne[0]),n=int(w->ne[1]);
    const auto *traits=ggml_get_type_traits(w->type);
    if(w->type!=GGML_TYPE_F32 && (!traits || !traits->to_float || k%traits->blck_size)) fail("unsupported weight verifier type",w->name,m);
    std::vector<float> row(k);
    double ref2=0,diff2=0,max_abs=0;
    constexpr int samples=32;
    for(int col=0;col<samples;++col) {
        const int j=(col*(n-1))/(samples-1);
        const auto *at=static_cast<const char *>(w->data)+size_t(j)*w->nb[1];
        if(w->type==GGML_TYPE_F32) std::memcpy(row.data(),at,size_t(k)*sizeof(float));
        else traits->to_float(at,row.data(),k);
        for(int i:{0,m-1}) {
            double ref=0;
            const float *activate=x+size_t(i)*k;
            for(int p=0;p<k;++p) ref+=double(row[p])*activate[p];
            const double out=y[size_t(i)*n+j];
            if(!std::isfinite(out)) fail("non-finite NPU result",w->name,m);
            const double err=out-ref;
            ref2+=ref*ref; diff2+=err*err; max_abs=std::max(max_abs,std::fabs(err));
        }
    }
    const double rel=std::sqrt(diff2/std::max(1e-18,ref2));
    std::uint64_t output_hash=14695981039346656037ULL;
    for (std::size_t i=0; i<std::size_t(m)*n; ++i) {
        std::uint32_t bits;
        std::memcpy(&bits,y+i,sizeof(bits));
        output_hash=(output_hash^bits)*1099511628211ULL;
    }
    std::fprintf(stderr,"FFN_NPU_VERIFY weight=%s type=%s M=%d K=%d N=%d samples=%d relative_l2=%.8f max_abs=%.7f output_hash=%016llx guard=%d\n",
                 w->name,ggml_type_name(w->type),m,k,n,2*samples,rel,max_abs,(unsigned long long)output_hash,guard);
    // Extra row counts are diagnostic. Preserve the original first-call tolerance.
    if(!std::isfinite(rel) || (guard && rel>0.04)) fail("verification exceeded 4% sampled relative L2 guard",w->name,m);
}
void compute(ggml_tensor *y,int ith,int,void *) {
    if(ith!=0) return;
    const auto *w=y->src[0]; const auto *x=y->src[1];
    const int m=int(x->ne[1]);
    const auto* activation=static_cast<const float*>(x->data);
    auto *out=static_cast<float*>(y->data);
    if(!w->data || !activation || !out) fail("CPU-accessible buffer unavailable",w->name,m);
    auto &s=state();
    std::lock_guard<std::mutex> lock(s.mu);
    const auto start=Clock::now();
    if(!npu_ffn(w,activation,out,m)) {
        const auto why=npu_ffn_last_stats();
        std::fprintf(stderr,"FFN_NPU_BACKEND_ERROR status=%d stage=%s\n",why.status,why.stage);
        fail("RKNN projection failed",w->name,m);
    }
    const auto prof=npu_ffn_last_stats();
    auto &v=s.measured[{m,prof.hardware_rows}];
    v.ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    ++v.calls;
    v.hits+=prof.cache_hit;
    v.setup+=prof.setup_ms; v.convert+=prof.activation_ms+prof.dequant_ms; v.sync+=prof.sync_ms; v.kernel+=prof.run_ms;
    v.create+=prof.create_ms; v.shape+=prof.shape_ms;
    s.reserved=std::max(s.reserved,size_t(prof.reserved_bytes));
    s.rknn_operations.emplace(w->name);
    if(s.verify) {
        const bool first=s.checked_weights.emplace(w->name).second;
        const bool extra=s.verify_all_rows && s.checked_rows.emplace(w->name,m).second;
        if(first || extra) compare_reference(w,activation,out,m,first);
    }
}
}

extern "C" ggml_tensor * ggml_mul_mat(ggml_context *ctx,ggml_tensor *a,ggml_tensor *b) {
    using Fn=ggml_tensor*(*)(ggml_context*,ggml_tensor*,ggml_tensor*);
    static Fn cpu=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"ggml_mul_mat"));
    if(!cpu) fail("could not resolve original ggml_mul_mat");
    if(!a->data) return cpu(ctx,a,b);
    auto &s=state();
    if(!s.selected(a->name)) return cpu(ctx,a,b);
    const int m=int(b->ne[1]);
    if(m<s.min_rows) {
        {
            std::lock_guard<std::mutex> lock(s.mu);
            ++s.small_cpu_graphs;
        }
        return cpu(ctx,a,b);
    }
    if(!npu_ffn_supports_shape(a->ne[0],a->ne[1]) || m>128 || a->ne[0]!=b->ne[0] || a->ne[2]!=1 || b->ne[2]!=1 ||
       a->ne[3]!=1 || b->ne[3]!=1 || b->type!=GGML_TYPE_F32 || !ggml_is_contiguous(a) || !ggml_is_contiguous(b)) {
        bool log_skip=false;
        {
            std::lock_guard<std::mutex> lock(s.mu);
            log_skip=(++s.unexpected_cpu_graphs==1);
        }
        if(log_skip)
            std::fprintf(stderr,"FFN_NPU_SKIPPED weight=%s M=%d K=%lld N=%lld\n",a->name,m,(long long)a->ne[0],(long long)a->ne[1]);
        return cpu(ctx,a,b);
    }
    {
        std::lock_guard<std::mutex> lock(s.mu);
        ++s.npu_graphs;
    }
    ggml_tensor *args[]={a,b};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,a->ne[1],m,1,1,args,2,compute,1,nullptr);
}
