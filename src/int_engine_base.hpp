#ifndef SGCHOLESKY_INT_ENGINE_BASE_HPP
#define SGCHOLESKY_INT_ENGINE_BASE_HPP

#include <cstddef>
#include <vector>
#include <array>

namespace sgchol {

class IntEngineBase {

public:

    virtual size_t nshell() = 0;
    virtual size_t aos_in_shell(const size_t s) = 0;
    virtual void fill_block(const size_t p, const size_t q, const size_t r, const size_t s, std::vector<double> & integrals) = 0;
    virtual void initialize_for_thread(const int tid) = 0;
    virtual void finalize_for_thread(const int tid) = 0;

    virtual ~IntEngineBase() {} // Virtual destructor

    size_t nao();
    void get_shell_starts_and_stops(std::vector<size_t> & starts, std::vector<size_t> & stops);
    std::vector<size_t> get_ao_to_shell_map();
    void initialize_for_all_threads();
    void finalize_for_all_threads();

    /**
     * @brief Return a vector of all "unique" shell quartets (pq|rs), in which p<=q, r<=s, and (pq)<=(rs).
     * @return A vector of unique shell quartets.
     */
    std::vector<std::array<size_t,4> > get_unique_shell_quartets() {
        const size_t nshell = this->nshell();
        std::vector<std::array<size_t,4> > shell_quartets;
        for (size_t s = 0; s < nshell; s++) {
        for (size_t r = 0; r <= s; r++) {
        for (size_t q = 0; q <= r; q++) {
        for (size_t p = 0; p <= q; p++) {
            const size_t pq = p + q*nshell;
            const size_t rs = r + s*nshell;
            if (pq <= rs) shell_quartets.push_back({p, q, r, s});
        } } } }
        return shell_quartets;
    }

};

void fill_dense_4index_eris(IntEngineBase * ie, double * eris);

void fill_dense_4index_eris(IntEngineBase * ie, std::vector<double> & eris);

} // end namespace sgchol

#endif