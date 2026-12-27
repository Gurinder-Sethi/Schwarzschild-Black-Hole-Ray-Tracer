#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
using namespace std;

constexpr double PI = 3.14159265358979323846;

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
inline Vec3 normalise(const Vec3& a) { return a / norm(a); }

struct RGB {
    int r = 0, g = 0, b = 0;
};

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

RayResult trace_ray(Vec3 x0, Vec3 v0, double step_param, bool adaptive = true, int max_steps = 50000, double escape_r = 1000.0) {
    Vec3 x = x0;
    Vec3 v = v0;
    double h2 = norm2(cross(x0, v0));
    double r0 = norm(x0);
    double r_esc = max(escape_r, r0);
    double E0 = energy(x0, v0, h2);

    double min_r = r0;
    double max_rel_dE = 0.0;
    double total_deflection = 0.0;
    Outcome outcome = Outcome::Undecided;

    for(int step = 0; step < max_steps; step++){
        double dl = adaptive ? (step_param * norm(x)) : step_param;

        Vec3 v_prev = v;
        rk4_step(x, v, h2, dl);
        total_deflection += atan2(norm(cross(v_prev, v)), dot(v_prev, v));

        double r = norm(x);
        if (r < min_r) min_r = r;

        if (r < 1.0){
            outcome = Outcome::Captured;
            break;
        }

        double E = energy(x, v, h2);
        double rel_dE = abs((E - E0) / E0);
        if (rel_dE > max_rel_dE) max_rel_dE = rel_dE;

        if (r > r_esc && dot(x, v) > 0.0){
            outcome = Outcome::Escaped;
            break;
        }
    }

    return {outcome, normalise(v), min_r, max_rel_dE, total_deflection};
}

Vec3 apply_static_observer(const Vec3& n, double D, bool use_correction) {
    if (!use_correction) return n;
    return {n.x, n.y, n.z * sqrt(1.0 - 1.0 / D)};
}

RGB sky_colour(const Vec3& d) {
    double dy = clamp(d.y, -1.0, 1.0);
    double theta = acos(dy);
    double phi = atan2(d.x, d.z);

    const double cell = 10.0 * PI / 180.0;
    int it = static_cast<int>(floor(theta / cell));
    int ip = static_cast<int>(floor(phi / cell));
    bool light_square = ((it + ip) & 1) == 0;

    if (phi >= 0.0){
        return light_square ? RGB{180, 215, 250} : RGB{45, 95, 175};
    } else{
        return light_square ? RGB{250, 225, 180} : RGB{195, 95, 35};
    }
}

double measure_shadow_angle(double D, double eta, bool use_correction) {
    Vec3 x0{0.0, 0.0, -D};
    double lo = 0.0;
    double hi = 0.5 * PI;
    for (int iter = 0; iter < 50; iter++){
        double mid = 0.5 * (lo + hi);
        Vec3 n{sin(mid), 0.0, cos(mid)};
        Vec3 v0 = apply_static_observer(n, D, use_correction);
        auto res = trace_ray(x0, v0, eta, true);
        if (res.outcome == Outcome::Undecided) {
            cerr << "Warning: shadow bisection undecided at D=" << D
                      << ", alpha=" << mid << "\n";
        }
        if (res.outcome == Outcome::Captured) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

int main() {
    cout << "=== Experiment A: Adaptive Step Bisection for b_c ===\n";
    const double z0 = -1000.0;
    const Vec3 v_inf{0.0, 0.0, 1.0};
    const double bc_exact = 1.5 * sqrt(3.0);
    const std::vector<double> etas = {0.05, 0.02, 0.01};

    cout << fixed << setprecision(5);
    for(double eta : etas){
        double lo = 2.0, hi = 3.0;
        for(int iter = 0; iter < 45; iter++){
            double mid = 0.5 * (lo + hi);
            auto res = trace_ray({mid, 0.0, z0}, v_inf, eta , true);
            if(res.outcome == Outcome::Undecided){
                cerr << "Warning: Experiment A undeciced at b=" << mid << ", eta=" << eta << "\n";
            }
            if(res.outcome == Outcome::Captured){
                lo = mid;
            } else{
                hi = mid;
            }
        }
        double bc = 0.5 * (lo + hi);
        cout << "eta = " << setw(4) << setprecision(2) << eta << "  ->  b_c = " << setprecision(5) << bc << "  (exact: " << bc_exact << ", err: " << scientific << setprecision(2) << abs(bc - bc_exact) << ")\n" << fixed;
    }

    const double eta_render = 0.02;

    cout << "\n=== Experiment C: Shadow Angular Radius (rad) ===\n";
    const vector<double> distances = {5.0, 10.0, 20.0, 100.0};
    cout << "   D   |  Synge exact |  corrected  | uncorrected |  |corr - Synge|\n";
    cout << "-------+--------------+-------------+-------------+----------------\n";
    for(double D : distances){
        double synge = asin(bc_exact * sqrt(1.0 - 1.0 / D) / D);
        double a_corr = measure_shadow_angle(D, eta_render, true);
        double a_raw = measure_shadow_angle(D, eta_render, false);

        cout << fixed << setprecision(1) << setw(6) << D << " | " << setprecision(6) << setw(12) << synge << " | " << setw(11) << a_corr << " | " << setw(11) << a_raw << " | " << scientific << setprecision(2) << abs(a_corr - synge) << "\n";
    }

    cout << "\n=== Experiment D: Einstein Ring at D = 20 ===\n";
    {
        const double D = 20.0;
        const Vec3 x0{0.0, 0.0, -D};
        double alpha_shadow = measure_shadow_angle(D, eta_render, true);

        double lo = alpha_shadow + 1e-4;
        double hi = 0.5 * PI;
        for(int iter = 0; iter < 50; iter++){
            double mid = 0.5 * (lo + hi);
            Vec3 n{sin(mid), 0.0, cos(mid)};
            Vec3 v0 = apply_static_observer(n, D, true);
            double alpha_coord = atan2(v0.x, v0.z);

            auto res = trace_ray(x0, v0, eta_render, true);
            double final_angle = alpha_coord - res.total_deflection;
            if(final_angle < 0.0){
                lo = mid;
            } else {
                hi = mid;
            }
        }
        double alpha_E = 0.5 * (lo + hi);
        double weak_E = sqrt(2.0 / D);

        Vec3 n_check{sin(alpha_E), 0.0, cos(alpha_E)};
        auto res_check = trace_ray(x0, apply_static_observer(n_check, D, true), eta_render, true);
        cout << fixed << setprecision(6);
        cout << "Measured Einstein ring : " << alpha_E << " rad (" << setprecision(3) << (alpha_E * 180.0 / PI) << " deg)\n";
        cout << setprecision(6);
        cout << "Weak-field sqrt(2/D)   : " << weak_E << " rad (" << setprecision(3) << (weak_E * 180.0 / PI) << " deg)\n";
        cout << setprecision(6);
        cout << "Final direction check  : (" << res_check.final_dir.x << ", " << res_check.final_dir.y << ", " << res_check.final_dir.z << ")\n";
    }

    cout << "\n=== Experiment B: Rendering 400x400 Shadow Image ===\n";
    const int W = 400;
    const int H = 400;
    const double D = 20.0;
    const double fov_rad = 60.0 * PI / 180.0;
    const double half_tan = tan(0.5 * fov_rad);
    const double aspect = static_cast<double>(H) / static_cast<double>(W);
    const Vec3 cam_pos{0.0, 0.0, -D};

    filesystem::create_directories("output");
    ofstream ppm("output/shadow.ppm");
    if(!ppm){
        cerr << "Failed to open output/shadow.ppm\n";
        return 1;
    }

    ppm << "P3\n" << W << " " << H << "\n255\n";

    int undeciced_count = 0;
    for(int j =0 ; j < H; j++){
        double t = (1.0 - 2.0 * (j + 0.5) / H) * half_tan * aspect;
        for(int i = 0; i < W; i++){
            double s = (2.0 * (i + 0.5) / W - 1.0) * half_tan;
            Vec3 n = normalise({s, t, 1.0});
            Vec3 v0 = apply_static_observer(n, D, true);

            auto res = trace_ray(cam_pos, v0, eta_render, true);
            RGB col{0, 0, 0};
            if(res.outcome == Outcome::Escaped){
                col = sky_colour(res.final_dir);
            } else if(res.outcome == Outcome::Undecided){
                col = RGB{255, 0, 255};
                ++undeciced_count;
            }
            ppm << col.r << ' ' << col.g << ' ' << col.b << '\n';
        }
    }

    cout << "Wrote output/shadow.ppm";
    if(undeciced_count > 0){
        cout << " (warning: " << undeciced_count << " undecided rays)";
    }
    cout << "\n";
    return 0;
}