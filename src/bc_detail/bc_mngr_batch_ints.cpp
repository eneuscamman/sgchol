#include <iostream>
#include <iomanip>
#include <omp.h>
#include "bc_manager.hpp"
#include "../utilities.hpp"

namespace sgchol {

// TODO: add documentation
void BatchedCholManager::compute_batch_integrals(IntEngineBase * ie, BatchData & currbd) {

    // allocate space for the integrals
    currbd.allocate_space();

    // compute the integrals one shell block at a time
    //batch_eri_timer.toggle();
    #pragma omp parallel for
    for (size_t isig = 0; isig < currbd.nsig_shp; isig++) {
        for (size_t jact = 0; jact < currbd.nact_shp; jact++) {
            const int tid = omp_get_thread_num();
            const size_t s1 = shell_pair_vec.at(isig).s1;
            const size_t s2 = shell_pair_vec.at(isig).s2;
            const size_t s3 = shell_pair_vec.at(jact).s1;
            const size_t s4 = shell_pair_vec.at(jact).s2;
            if ( s1 < s2 || s3 < s4 ) {
                #pragma omp critical
                {
                    std::string m1("Error in compute_batch_integrals: found upper triangular ");
                    std::string m2("shell pair when evaluating batch's integrals");
                    std::cerr << m1 << m2 << std::endl;
                    throw std::runtime_error(m1 + m2);
                }
            }
            ie->fill_block(s1, s2, s3, s4, *work.at(tid));
            //                 p1, p2, p3, p4
            const size_t range1 = shell_pair_vec.at(isig).range1;
            const size_t range2 = shell_pair_vec.at(isig).range2;
            const size_t range3 = shell_pair_vec.at(jact).range1;
            const size_t range4 = shell_pair_vec.at(jact).range2;
            const size_t stride1 = 1;
            const size_t stride2 = stride1 * range1;
            const size_t stride3 = stride2 * range2;
            const size_t stride4 = stride3 * range3;
            const size_t start12 = shell_pair_vec.at(isig).aop_start;
            const size_t start34 = shell_pair_vec.at(jact).aop_start;
            for (size_t p4 = 0; p4 < range4; p4++) {
                const size_t p3start = ( s3 == s4 ? p4 : 0 );
                for (size_t p3 = p3start; p3 < range3; p3++) {
                    const size_t p34f = currbd.nsig_aop * ( start34 + ( s3 == s4 ? cmpd_p_le_q_lt_n(p4, p3, range3)
                                                                                    : p3 + p4*range3 ) );
                    const size_t p34w = p3 * stride3 + p4 * stride4;
                    for (size_t p2 = 0; p2 < range2; p2++) {
                        const size_t p1start = ( s1 == s2 ? p2 : 0 );
                        for (size_t p1 = p1start; p1 < range1; p1++) {
                            const size_t p12f = start12 + ( s1 == s2 ? cmpd_p_le_q_lt_n(p2, p1, range1)
                                                                        : p1 + p2*range1 );
                            const size_t p12w = p1 * stride1 + p2 * stride2;
                            const size_t pos = p12f + p34f;
                            const double val = work.at(tid)->at(p12w + p34w);
                            currbd.cfs->at(pos) = val;
                            currbd.saved_eris->at(pos) = val;
                        }
                    }
                }
            }
        }
    }
    //batch_eri_timer.toggle();

}

} // end namespace sgchol