#include "graticule/graticule.hpp"
#include "rabitqlib/core/encoder.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace graticule;
int main() {
    std::mt19937 engine(4921);
    std::normal_distribution<float> normal;
    for (unsigned d:{64,128,1024}) {
        const auto transform=rotation(d,918);
        for (unsigned sample=0;sample<24;++sample) {
            Vector r(d),anchor(d),rotated(d),zero(d);
            for (auto& v:r)v=normal(engine);
            for (auto& v:anchor)v=normal(engine);
            r=unit(r);anchor=unit(anchor);
            Vector residual(d);
            for (unsigned j=0;j<d;++j) residual[j]=r[j]-anchor[j];
            for (unsigned j=0;j<d;++j) rotated[j]=dot(std::span(transform).subspan(std::size_t(j)*d,d),residual);
            std::vector<int> signs(d);
            float add=0,rescale=0,error=0;
            rabitqlib::quant::rabitq_impl::one_bit::one_bit_code_with_factor(
                rotated.data(),zero.data(),d,signs.data(),add,rescale,error,rabitqlib::METRIC_L2);
            const auto code=encode(r,anchor,transform);
            for(unsigned j=0;j<d;++j)
                if (((code.signs[j/8]>>(j%8))&1)!=signs[j]) throw std::runtime_error("sign mismatch");
            auto near=[](float a,float b){return std::abs(a-b)<2e-5f*(1+std::abs(a));};
            if (!near(add,code.norm*code.norm) ||
                !near(rescale,-4*code.norm/(std::sqrt(float(d))*code.alignment)))
                throw std::runtime_error("factor mismatch with the upstream encoder");
        }
    }
    std::cout<<"RaBitQ signs and equivalent factors match upstream on 72 rotated residuals\n";
}
