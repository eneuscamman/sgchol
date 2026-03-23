#ifndef SGCHOLESKY_TIMERS_HPP
#define SGCHOLESKY_TIMERS_HPP

#include <chrono>
#include <string>

namespace sgchol {

/**
 * @class PrintOnDestructTimer
 *
 * @brief A timer that prints the elapsed time when it goes out of scope or is otherwise destroyed.
 */
class PrintOnDestructTimer {

    private:

    bool m_running;
    std::chrono::duration<double> m_elasped_seconds;
    std::chrono::high_resolution_clock::time_point m_start_point;
    std::string m_name;

    public:

    PrintOnDestructTimer(const std::string & name);
    ~PrintOnDestructTimer();
    void toggle();

};

} // end namespace sgchol

#endif