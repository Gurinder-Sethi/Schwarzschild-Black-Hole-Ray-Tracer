#pragma once

#include <algorithm>
#include <cmath>
#include "geodesic.hpp"
using namespace std;

struct Camera {
    double D;
    double elev_rad;
    double fov_rad;
    int W, H;

    Vec3 pos;
    Vec3 r_hat;
    Vec3 forward;
    Vec3 right;
    Vec3 up;
    double half_tan;
    double aspect;

    Camera(double D_, double elev_deg, double fov_deg, int W_, int H_)
        : D(D_), elev_rad(elev_deg * PI / 180), fov_rad(fov_deg * PI / 180), W(W_), H(H_) {
            pos = {0.0, D * sin(elev_rad), -D * cos(elev_rad)};
            r_hat = pos / D;
            forward = r_hat * (-1.0);
            right = normalise(cross(Vec3{0.0, 1.0, 0.0}, forward));
            up = cross(forward, right);
            half_tan = tan(0.5 * fov_rad);
            aspect = static_cast<double>(H) / static_cast<double>(W);
        }

        Vec3 sample_dir(double px, double py) const {
            double s = (2.0 * px / W - 1.0) * half_tan;
            double t = (1.0 - 2.0 * py / H) * half_tan * aspect;
            return normalise(s * right + t * up + forward);
        }

        Vec3 pixel_dir(int i, int j) const {
            return sample_dir(i + 0.5, j + 0.5);
        }

        Vec3 to_coord_velocity(const Vec3& n, bool gravity_on) const {
            if(!gravity_on) return n;
            double f = sqrt(1.0 - 1.0 / D) - 1.0;
            return n + (f* dot(n, r_hat)) * r_hat;
        }
};

enum class DiskOutcome { DiskHit, Captured, Escaped, Undecided};

struct DiskRayResult {
    DiskOutcome outcome;
    double hit_r;
    Vec3 hit_pos;
    int crossings;
    double g;
    Vec3 final_dir;
    double delay;
};

inline double photon_lambda(const Vec3& x0, const Vec3& v0, double D) {
    Vec3 h_vec = cross(x0, v0);
    double h2 = norm2(h_vec);
    double two_E = norm2(v0) - h2 / (D * D * D);
    return -h_vec.y / sqrt(two_E);
}

inline double redshift_g(double r, double lambda, double D) {
    double omega = 1.0 / sqrt(2.0 * r * r * r);
    double denom = sqrt(1.0 - 1.0 / D) * (1.0 - omega * lambda);
    return sqrt(1.0 - 1.5 / r) / denom;
}

inline DiskRayResult trace_disk_ray(Vec3 x0, Vec3 v0, double D, double eta, bool gravity_on = true, double r_in = 3.0, double r_out = 12.0, int max_steps = 50000, double escape_r = 1000.0, double stop_r = 1.0) {
    Vec3 x = x0;
    Vec3 v = v0;
    double h2 = norm2(cross(x0, v0));
    double r0 = norm(x0);
    double two_E = norm2(v0) - (gravity_on ? h2 / (r0 * r0 * r0) : 0.0);
    double sqrt_2E = sqrt(max(two_E, 0.0));
    double lambda = photon_lambda(x0, v0, D);
    double r_esc = max(escape_r, r0);
    int m = 0;
    double delay = 0.0;

    for(int step = 0; step < max_steps; step++){
        Vec3 x_old = x;
        double r_old = norm(x_old);
        double dl = eta * r_old;

        rk4_step(x, v, h2, dl, gravity_on);
        double r_new = norm(x);

        double inv_old = gravity_on ? (1.0 / (1.0 - 1.0 / r_old)) : 1.0;

        if((x_old.y > 0.0 && x.y <= 0.0) || (x_old.y < 0.0 && x.y >= 0.0)){
            ++m;
            double f = x_old.y / (x_old.y - x.y);
            Vec3 x_hit = x_old + f * (x - x_old);
            double r_hit = norm(x_hit);

            if(r_hit >= r_in && r_hit <= r_out){
                double inv_end = (gravity_on && r_new > 1.0) ? (1.0 / (1.0 - 1.0 / r_new)) : (gravity_on ? (1.0 / (1.0 - 1.0 / r_hit)) : 1.0);
                double hit_delay = delay + sqrt_2E * (f * dl) * 0.5 * (inv_old + inv_end);
                double g = gravity_on ? redshift_g(r_hit, lambda, D) : 1.0;
                return {DiskOutcome::DiskHit, r_hit, x_hit, m, g, normalise(v), hit_delay};
            }
        }

        if (gravity_on && r_new <= 1.0) {
            return {DiskOutcome::Captured, r_new, x, m, 0.0, normalise(v), delay};
        }

        double inv_new = gravity_on ? (1.0 / (1.0 - 1.0 / r_new)) : 1.0;
        delay += sqrt_2E * dl * 0.5 * (inv_old + inv_new);

        if (gravity_on && r_new < stop_r) {
            return {DiskOutcome::Captured, r_new, x, m, 0.0, normalise(v), delay};
        }
        if (r_new > r_esc && dot(x, v) > 0.0) {
            return {DiskOutcome::Escaped, 0.0, x, m, 0.0, normalise(v), delay};
        }
    }

    return {DiskOutcome::Undecided, 0.0, x, m, 0.0, normalise(v), delay};
}

inline double disk_temp_norm(double r, double r_in = 3.0) {
    if(r <= r_in) return 0.0;
    auto T_raw = [&](double rad){
        return pow(rad, -0.75) * pow(1.0 - sqrt(r_in / rad), 0.25);
    };
    const double r_peak = (49.0 / 36.0) * r_in;
    return clamp(T_raw(r) / T_raw(r_peak), 0.0, 1.0);
}