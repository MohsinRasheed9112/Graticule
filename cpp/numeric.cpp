#include "graticule/graticule.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace graticule {
namespace {
constexpr std::size_t block = 8;
void products_scalar(const float* a, const float* b, float* out) {
    for (unsigned i=0;i<block;++i) out[i]=a[i]*b[i];
}
#if defined(__x86_64__)
__attribute__((target("avx2"))) void products_avx2(const float* a,const float* b,float* out) {
    _mm256_storeu_ps(out,_mm256_mul_ps(_mm256_loadu_ps(a),_mm256_loadu_ps(b)));
}
__attribute__((target("avx512f"))) void products_avx512(const float* a,const float* b,float* out) {
    _mm512_storeu_ps(out,_mm512_mul_ps(_mm512_loadu_ps(a),_mm512_loadu_ps(b)));
}
#endif
float reduce8(const float* p) {
    return ((p[0]+p[1])+(p[2]+p[3])) + ((p[4]+p[5])+(p[6]+p[7]));
}
}
float dot(std::span<const float> a,std::span<const float> b,Kernel kernel) {
    if (a.size()!=b.size()) throw std::invalid_argument("dot dimensions");
    float total=0;
    std::size_t i=0;
#if defined(__x86_64__)
    static const bool avx512=__builtin_cpu_supports("avx512f");
    static const bool avx2=__builtin_cpu_supports("avx2");
    if (kernel==Kernel::native && avx512) {
        for (;i+16<=a.size();i+=16) {
            float p[16];products_avx512(a.data()+i,b.data()+i,p);
            total+=reduce8(p);total+=reduce8(p+8);
        }
    }
#endif
    for (;i+8<=a.size();i+=8) {
        float p[8];
#if defined(__aarch64__)
        if (kernel==Kernel::native) {
            vst1q_f32(p,vmulq_f32(vld1q_f32(a.data()+i),vld1q_f32(b.data()+i)));
            vst1q_f32(p+4,vmulq_f32(vld1q_f32(a.data()+i+4),vld1q_f32(b.data()+i+4)));
        } else
#elif defined(__x86_64__)
        if (kernel==Kernel::native && avx2) products_avx2(a.data()+i,b.data()+i,p);
        else
#endif
        products_scalar(a.data()+i,b.data()+i,p);
        total+=reduce8(p);
    }
    if (i<a.size()) {
        float p[8]{};
        for (std::size_t j=i;j<a.size();++j) p[j-i]=a[j]*b[j];
        total+=reduce8(p);
    }
    return total;
}
Vector unit(Vector x,Kernel kernel) {
    float norm=std::sqrt(dot(x,x,kernel));
    if (!(norm>0) || !std::isfinite(norm)) throw std::invalid_argument("cannot normalize a non-finite or zero vector");
    for (float& v:x) v/=norm;
    return x;
}
std::uint16_t half(float value) {
    auto bits=std::bit_cast<std::uint32_t>(value);
    std::uint32_t sign=(bits>>16)&0x8000;
    int exp=int((bits>>23)&255)-127;
    auto sig=bits&0x7fffff;
    if (exp==128) return sign|0x7c00|(sig?0x200:0);
    if (exp>15) return sign|0x7c00;
    if (exp<-25) return sign;
    const bool sub=exp<-14;
    if (sub) sig|=0x800000;
    unsigned shift=sub?unsigned(-exp-1):13;
    auto base=sig>>shift;
    auto rest=sig&((1U<<shift)-1);
    auto midpoint=1U<<(shift-1);
    base+=rest>midpoint || (rest==midpoint && (base&1));
    return std::uint16_t(sign+(sub?0:std::uint32_t(exp+15)<<10)+base);
}
float unhalf(std::uint16_t value) {
    unsigned exponent=(value>>10)&31, mantissa=value&1023;
    float number=exponent==31?(mantissa?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity()):
        exponent?std::ldexp(float(1024+mantissa),int(exponent)-25):std::ldexp(float(mantissa),-24);
    return value&0x8000?-number:number;
}
Prefix Prefix::of(std::uint64_t address,unsigned length) {
    if (length>64) throw std::out_of_range("prefix length");
    return {length==0?0:(address>>(64-length))<<(64-length),length};
}
bool Prefix::contains(std::uint64_t address) const {return of(address,length).bits==bits;}

std::uint64_t Axis::split(float y,unsigned bits) const {
    if (!std::isfinite(y) || bits>63) throw std::invalid_argument("chart coordinate");
    y=std::clamp(y,lower,upper);
    float lo=lower, hi=upper, cut=median;
    std::uint64_t result=0;
    for (unsigned i=0;i<bits;++i) {
        if (i==1) cut=(result&1)?right:left;
        if (i>=2) cut=lo+(hi-lo)*0.5f;
        bool side=y>cut;
        if (side) lo=cut; else hi=cut;
        result=(result<<1)|side;
    }
    return result;
}
std::pair<float,float> Axis::interval(std::uint64_t bits,unsigned depth) const {
    float lo=lower,hi=upper,cut=median;
    bool side=false;
    for (unsigned i=0;i<depth;++i) {
        if (i==1) cut=side?right:left;
        if (i>=2) cut=lo+(hi-lo)*0.5f;
        side=(bits>>(depth-i-1))&1;
        if (side) lo=cut; else hi=cut;
    }
    return {lo,hi};
}

Vector rotation(unsigned d,std::uint64_t seed) {
    if (!d) throw std::invalid_argument("rotation dimension");
    // Seeded Gaussian matrix followed by twice-reorthogonalized QR. Persist the
    // resulting FP32 bytes so decoders never depend on a host libm or LAPACK.
    auto next=[&]() {
        seed+=0x9e3779b97f4a7c15ULL;
        auto z=seed;
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return ((z^(z>>31))>>11)*0x1.0p-53;
    };
    std::vector<double> rows(std::size_t(d)*d);
    for (unsigned i=0;i<d;++i) {
        auto* row=rows.data()+std::size_t(i)*d;
        for (unsigned j=0;j<d;j+=2) {
            const auto radius=std::sqrt(-2*std::log(std::max(next(),0x1.0p-53)));
            const auto phase=6.2831853071795864769*next();
            row[j]=radius*std::cos(phase);
            if (j+1<d) row[j+1]=radius*std::sin(phase);
        }
        for (unsigned pass=0;pass<2;++pass) for (unsigned j=0;j<i;++j) {
            auto* prev=rows.data()+std::size_t(j)*d;
            double projection=0;
            for (unsigned t=0;t<d;++t) projection+=row[t]*prev[t];
            for (unsigned t=0;t<d;++t) row[t]-=projection*prev[t];
        }
        double norm=0;
        for (unsigned j=0;j<d;++j) norm+=row[j]*row[j];
        norm=std::sqrt(norm);
        if (!(norm>1e-14)) throw std::runtime_error("degenerate rotation");
        for (unsigned j=0;j<d;++j) row[j]/=norm;
    }
    return Vector(rows.begin(),rows.end());
}
Code encode(std::span<const float> x,std::span<const float> anchor,std::span<const float> transform,Kernel kernel) {
    const auto d=x.size();
    if (!d || anchor.size()!=d || transform.size()!=d*d) throw std::invalid_argument("codec dimensions");
    Vector residual(d),rotated(d),sign(d);
    for (std::size_t j=0;j<d;++j) residual[j]=x[j]-anchor[j];
    Code out{std::vector<std::uint8_t>((d+7)/8),std::sqrt(dot(residual,residual,kernel)),0};
    if (!out.norm) return out;
    const float inverse=1/std::sqrt(float(d));
    for (std::size_t j=0;j<d;++j) {
        rotated[j]=dot(transform.subspan(j*d,d),residual,kernel);
        bool bit=rotated[j]>0;
        if (bit) out.signs[j/8]|=std::uint8_t(1U<<(j%8));
        sign[j]=bit?inverse:-inverse;
    }
    out.alignment=dot(rotated,sign,kernel)/out.norm;
    return out;
}
Estimate estimate(const Code& code,std::span<const float> q,std::span<const float> anchor,
                  std::span<const float> transform,float epsilon) {
    const auto d=q.size();
    if (code.signs.size()!=(d+7)/8 || transform.size()!=d*d || anchor.size()!=d)
        throw std::invalid_argument("scan dimensions");
    const float base=dot(q,anchor);
    if (code.norm==0) return {base,0};
    if (!(code.alignment>0)) return {base,2*code.norm*std::sqrt(dot(q,q))};
    Vector packed(d),qr(d);
    const float inverse=1/std::sqrt(float(d));
    for (std::size_t j=0;j<d;++j) {
        qr[j]=dot(transform.subspan(j*d,d),q);
        packed[j]=code.signs[j/8]&(1U<<(j%8))?inverse:-inverse;
    }
    const float score=base+code.norm*dot(qr,packed)/code.alignment;
    const float angle=std::min(code.alignment,1.0f);
    const float bound=code.norm*std::sqrt(dot(q,q))*std::sqrt(std::max(0.0f,1-angle*angle))/angle;
    // A negative epsilon selects the deterministic Cauchy-Schwarz bound.
    const float factor=epsilon<0||d<3?1.0f:std::min(1.0f,epsilon/std::sqrt(float(d-1)));
    return {score,bound*factor+8*std::numeric_limits<float>::epsilon()*(std::abs(score)+code.norm+1)};
}
}
