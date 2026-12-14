#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <chrono>
#include <iomanip>

struct FourVector {
    double px, py, pz, e;
    double pt() const { return std::sqrt(px * px + py * py); }
    double invariant_mass() const {
        double p2 = px * px + py * py + pz * pz;
        double m2 = e * e - p2;
        return (m2 > 0.0) ? std::sqrt(m2) : 0.0;
    }
};

int main() {
    std::ifstream file("data/particles_stream.csv");
    if (!file.is_open()) {
        std::cerr << "Error: Could not open data/particles_stream.csv\n";
        return 1;
    }

    auto start = std::chrono::high_resolution_clock::now();

    std::string line, channel;
    std::getline(file, line); // skip header

    long long ggf_count = 0, ttbar_count = 0;
    double ggf_pt_sum = 0.0, ttbar_pt_sum = 0.0;
    double max_pt_seen = 0.0;

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string eid_str, px_s, py_s, pz_s, e_s;
        std::getline(ss, channel, ',');
        std::getline(ss, eid_str, ',');
        std::getline(ss, px_s, ',');
        std::getline(ss, py_s, ',');
        std::getline(ss, pz_s, ',');
        std::getline(ss, e_s, ',');

        FourVector fv{std::stod(px_s), std::stod(py_s), std::stod(pz_s), std::stod(e_s)};
        double pt = fv.pt();
        if (pt > max_pt_seen) max_pt_seen = pt;

        if (channel == "ggf") {
            ggf_count++;
            ggf_pt_sum += pt;
        } else {
            ttbar_count++;
            ttbar_pt_sum += pt;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    long long total = ggf_count + ttbar_count;

    std::cout << "=== C++17 Relativistic 4-Vector Kinematics Engine ===\n";
    std::cout << "Total Particle 4-Vectors Processed : " << total << "\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Higgs (ggF) Mean Particle pT       : " << (ggf_pt_sum / ggf_count) << " GeV\n";
    std::cout << "Top-Quark (ttbar) Mean Particle pT : " << (ttbar_pt_sum / ttbar_count) << " GeV\n";
    std::cout << "Peak Transverse Momentum (pT)      : " << max_pt_seen << " GeV\n";
    std::cout << "Processing Time (-O3 Native C++)   : " << ms << " ms ("
              << static_cast<long long>((total / ms) * 1000.0) << " particles/sec)\n";
    return 0;
}
