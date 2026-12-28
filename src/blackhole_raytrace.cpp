#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
using namespace std;

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x, y += o.y, z+= o.z; return *this; }
};

inline Vec3 operator*(double s, const Vec3& v) { return v * s; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y *b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm2(const Vec3& a) { return dot(a,a); }
inline double norm(const Vec3& a) { return sqrt(norm2(a)); }

Vec3 accel(const Vec3& x, double h2) {
    double r2 = norm2(x);
    double r = sqrt(r2);
    double inv_r5 = 1.0 / (r2 * r2 * r);
    return x * (-1.5 * h2 * inv_r5);
}

double energy(const Vec3& x, const Vec3& v, double h2) {
    double r2 = norm2(x);
    double r = sqrt(r2);
    return 0.5 * norm2(v) - 0.5 * h2 / (r2 * r);
}

void rk4_step(Vec3& x, Vec3& v, double h2, double dl) {
    Vec3 k1x = v;
    Vec3 k1v = accel(x, h2);

    Vec3 k2x = v + 0.5 * dl * k1v;
    Vec3 k2v = accel(x + 0.5 * dl * k1x, h2);

    Vec3 k3x = v + 0.5 * dl * k2v;
    Vec3 k3v = accel(x + 0.5 * dl * k2x, h2);

    Vec3 k4x = v + dl * k3v;
    Vec3 k4v = accel(x + dl * k3x, h2);

    x += (dl / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
    v += (dl / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
}

enum class Outcome { Captured, Escaped, Undecided };

struct RayResult {
    Outcome outcome;
    Vec3 final_dir;
    double min_r;
    double max_rel_dE;
    double total_deflection;
};

RayResult trace_ray(Vec3 x0, Vec3 v0, double dl, int max_steps = 500000, vector<Vec3>* record_path = nullptr) {
    Vec3 x = x0;
    Vec3 v = v0;
    double h2 = norm2(cross(x0, v0));
    double r0 = norm(x0);
    double E0 = energy(x0, v0, h2);

    double min_r = r0;
    double max_rel_dE = 0.0;
    double total_deflection = 0.0;
    Outcome outcome = Outcome::Undecided;

    for(int step = 0; step < max_steps; step++){
        if(record_path && abs(x.x) < 12.0 && abs(x.z) < 12.0){
            record_path->push_back(x);
        }

        Vec3 v_prev = v;
        rk4_step(x, v, h2, dl);
        total_deflection += std::atan2(norm(cross(v_prev, v)), dot(v_prev, v));

        double r = norm(x);
        if(r < min_r) min_r = r;

        if(r < 1.0){
            outcome = Outcome::Captured;
            break;
        }

        double E = energy(x, v, h2);
        double rel_dE = abs((E - E0) / E0);
        if(rel_dE > max_rel_dE) max_rel_dE = rel_dE;
        
        if(r > r0 && dot(x, v) > 0.0) {
            outcome = Outcome::Escaped;
            break;
        }
    }

    return {outcome, v / norm(v), min_r, max_rel_dE, total_deflection};
}

int main() {
    const double z0 = -1000.0;
    const Vec3 v0{0.0, 0.0, 1.0};
    const vector<double> dls = {0.1, 0.05, 0.01};
    
    cout << "=== Experiment A: Critical Impact Parameter b_c ===\n";
    cout << fixed << setprecision(4);
    for(double dl : dls){
        int max_steps = static_cast<int>(5000.0 / dl);
        double lo = 2.0, hi = 3.0;
        for(int iter = 0; iter < 40; iter++){
            double mid = 0.5 * (lo + hi);
            auto res = trace_ray({mid, 0.0, z0}, v0, dl, max_steps);
            if (res.outcome == Outcome::Undecided){
                std::cerr << "Warning: ray at b = " << mid << " (dl = " << dl << ") hit max_steps (" << max_steps << ") and is undecided.\n";
            }
            if(res.outcome == Outcome::Captured){
                lo = mid;
            } else{
                hi = mid;
            }
        }
        cout << "dl = " << setw(4) << dl << "  ->  b_c = " << 0.5 * (lo + hi) << "  (exact :" << 1.5 * sqrt(3.0) << ")\n";
    }

    cout << "\n=== Experiment B: Max |dE/E| ===\n";
    cout << scientific << setprecision(3);
    const vector<double> test_b = {2.6, 3.0, 5.0, 10.0};
    cout << "   b   |  dl = 0.1  |  dl = 0.05  |  dl = 0.01  | 0.1/0.05 | 0.05/0.1\n";
    cout << "-------+------------+-------------+-------------+----------+---------\n";
    for(double b : test_b){
        double errs[3];
        for(int i = 0; i < 3; i++){
            int max_steps = static_cast<int>(5000.0 / dls[i]);
            auto res = trace_ray({b, 0.0, z0}, v0, dls[i], max_steps);
            if (res.outcome == Outcome::Undecided){
                std::cerr << "Warning: Experiment B ray at b = " << b << " (dl = " << dls[i] << ") hit max_steps.\n";
            }
            errs[i] = res.max_rel_dE;
        }
        double r_half  = (errs[1] > 0.0) ? (errs[0] / errs[1]) : 0.0;
        double r_fifth = (errs[2] > 0.0) ? (errs[1] / errs[2]) : 0.0;

        cout << fixed << setprecision(1) << setw(6) << b << " | " << scientific << setprecision(3) << errs[0] << "  | " << errs[1] << "  | " << errs[2] << "  | " << fixed << setprecision(1) << setw(7) << r_half << "x | " << setw(8) << r_fifth << "x\n";
    }

    cout << "\n=== Experiment C: Deflection Angle (dl = 0.01) ===\n";
    const vector<double> weak_b = {10.0, 20.0, 40.0};
    const double dl_c = 0.01;
    const int steps_c = static_cast<int>(5000.0 / dl_c);
    cout << "   b   |  measured (rad) |   2/b (rad)   |  rel diff\n";
    cout << "-------+-----------------+---------------+----------\n";
    for(double b : weak_b){
        auto res = trace_ray({b, 0.0, z0}, v0, dl_c, steps_c);
        double alpha = res.total_deflection;
        double approx = 2.0 / b;
        double rel_diff = (alpha - approx) / approx;
        cout << fixed << setprecision(1) << setw(6) << b << " | " << setprecision(6) << setw(15) << alpha << " | " << setw(13) << approx << " | " << setprecision(2) << (100 * rel_diff) << "%\n";
    }

    const vector<double> plot_b = {2.0, 2.5, 2.59, 2.6, 2.7, 3.0, 4.0};
    filesystem::create_directories("output");
    ofstream csv("output/trajectories.csv");
    csv << "b,x,z\n";
    csv << fixed << setprecision(6);
    for(double b : plot_b){
        vector<Vec3> path;
        trace_ray({b, 0.0, z0}, v0, 0.01, 500000, &path);
        for(const auto&p : path){
            csv << b << "," << p.x << "," << p.z << "\n";
        }
    }
    cout << "\nWrote trajectories.csv for Experiment D.\n";
    return 0;
}