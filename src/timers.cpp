#include <iostream>
#include <iomanip>
#include "timers.hpp"

/**
 * @brief Constructor sets the timer's name, sets the elapsed time to 0, and sets the running flag to false.
 *
 * @param name The name for the timer.
 */
sgchol::PrintOnDestructTimer::PrintOnDestructTimer(const std::string & name)
    : m_running(false), m_elasped_seconds(0.0), m_name(name) {}

/**
 * @brief Toggles the timer on and off and updates the elapsed time.
 */
void sgchol::PrintOnDestructTimer::toggle() {
    auto tp = std::chrono::high_resolution_clock::now();
    if (m_running) {
        m_elasped_seconds = m_elasped_seconds + ( tp - m_start_point );
    } else {
        m_start_point = tp;
    }
    m_running = !m_running;
}

/**
 * @brief Destructor prints the name of the timer and the elapsed time.
 */
sgchol::PrintOnDestructTimer::~PrintOnDestructTimer() {
    if (m_running) {
        toggle();
    }
    std::cout << "Timer "
              << std::setw(40) << m_name
              << "    clocked "
              << std::setw(18) << std::setprecision(6) << std::fixed << m_elasped_seconds.count()
              << "    seconds" << std::endl;
}
