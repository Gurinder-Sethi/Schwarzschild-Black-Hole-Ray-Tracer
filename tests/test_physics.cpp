#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include "postprocess.hpp"
using namespace std;

double max_energy_drift_fixed(double b, double dl) {
    Vec3 x{b, 0.0, -1000.0};
    Vec3 v{0.0, 0.0, 1.0};
    double h2 = norm2(cross(x, v));
    double r0 = norm(x);
    double E0 = energy(x, v, h2);
    double max_rel_dE = 0.0;
    int max_steps = static_cast<int>(5000.0 / dl);

    for(int step = 0; step < max_steps; step++){
        rk4_step(x, v, h2, dl, true);
        double r = norm(x);
        if (r < 1.0) break;

        double E = energy(x, v, h2);
        double rel_dE = abs((E - E0) / E0);
        if(rel_dE > max_rel_dE) max_rel_dE = rel_dE;

        if(r > r0 && dot(x, v) > 0.0) break;
    }
    return max_rel_dE;
}

bool report(const string& name, bool ok, double got, double expected, double tol) {
    cout << (ok ? "[PASS] " : "[FAIL] ") << left << setw(38) << name << right << " | got: " << fixed << setprecision(8) << setw(12) << got << " | exp: " << setw(12) << expected << " | err: " << scientific << setprecision(2) << abs(got - expected) << " (tol " << tol << ")\n";
    return ok;
}

int main() {
    bool all_ok = true;
    const double bc_exact = 1.5 * sqrt(3.0);

    {
        double lo = 2.0, hi = 3.0;
        for(int iter = 0; iter < 50; iter++){
            double mid = 0.5 * (lo + hi);
            auto res = trace_disk_ray({mid, 0.0, -1000.0}, {0.0, 0.0, 1.0}, 1000.0, 0.01, true, 0.0, 0.0);
            if(res.outcome == DiskOutcome::Captured) lo = mid;
            else hi = mid;
        }
        double bc = 0.5 * (lo + hi);
        double tol = 1e-5;
        all_ok &= report("Critical impact parameter b_c", abs(bc - bc_exact) < tol, bc, bc_exact, tol);
    }

    for(double D : {5.0, 20.0, 100.0}){
        Vec3 x0{0.0, 0.0, -D};
        double lo = 0.0, hi = 0.5 * PI;
        for(int iter = 0; iter < 55; iter++){
            double mid = 0.5 * (lo + hi);
            Vec3 n{sin(mid), 0.0, cos(mid)};
            Vec3 v0{n.x, n.y, n.z * sqrt(1.0 - 1.0 / D)};
            auto res = trace_disk_ray(x0, v0, D, 0.01, true, 0.0, 0.0);
            if(res.outcome == DiskOutcome::Captured) lo = mid;
            else hi = mid;
        }
        double alpha = 0.5 * (lo + hi);
        double synge = asin(bc_exact * sqrt(1.0 - 1.0 / D) / D);
        double tol = 1e-7;
        string label = "Shadow radius (D = " + to_string(static_cast<int>(D)) + ")";
        all_ok &= report(label, abs(alpha - synge) < tol, alpha, synge, tol);
    }

    {
        double drift = max_energy_drift_fixed(3.0, 0.05);
        double tol = 1e-8;
        all_ok &= report("Energy drift (b = 3, dl = 0.05)", drift < tol, drift, 0.0, tol);
    }

    {
        double e_coarse = max_energy_drift_fixed(5.0, 0.1);
        double e_fine   = max_energy_drift_fixed(5.0, 0.05);
        double ratio = e_coarse / e_fine;
        bool ok = (ratio >= 14.0 && ratio <= 18.0);
        all_ok &= report("RK4 order ratio (b = 5, 0.1/0.05)", ok, ratio, 16.0, 2.0);
    }

    {
        Camera cam(30.0, 10.0, 50.0, 800, 450);
        Vec3 n = cam.pixel_dir(300, 235);
        auto res = trace_disk_ray(cam.pos, n, 30.0, 0.02, false);
        double t_exact = -cam.pos.y / n.y;
        Vec3 x_exact = cam.pos + t_exact * n;
        double err = (res.outcome == DiskOutcome::DiskHit) ? norm(res.hit_pos - x_exact) : 1e9;
        double tol = 1e-10;
        all_ok &= report("Flat-space disk intersection", err < tol, err, 0.0, tol);
    }

    {
        const double r1 = 30.0;
        auto res = trace_disk_ray({0.0, 0.0, -r1}, {0.0, 0.0, 1.0}, r1, 0.02, true, 0.0, 0.0, 50000, 1000.0, 3.0);
        double r2 = res.hit_r;
        double t_exact = (r1 - r2) + log((r1 - 1.0) / (r2 - 1.0));
        double tol = 1e-3;
        all_ok &= report("Radial Shapiro travel time", abs(res.delay - t_exact) < tol, res.delay, t_exact, tol);
    }

    {
        const double D = 30.0;
        Camera cam(D, 10.0, 50.0, 800, 450);
        double ang = 7.0 * PI / 180.0;
        Vec3 n = cos(ang) * cam.forward + sin(ang) * cam.up;
        Vec3 v0 = cam.to_coord_velocity(n, true);
        auto res = trace_disk_ray(cam.pos, v0, D, 0.02, true);
        double g_exact = sqrt(1.0 - 1.5 / res.hit_r) / sqrt(1.0 - 1.0 / D);
        bool ok = (res.outcome == DiskOutcome::DiskHit) && (abs(res.g - g_exact) < 1e-9);
        all_ok &= report("Centre-column redshift g (e = 10)", ok, res.g, g_exact, 1e-9);
    }

    {
        const double D = 30.0;
        Camera cam(D, 10.0, 50.0, 800, 450);
        int i_left = 300, i_right = 799 - i_left, j = 235;

        Vec3 v_left  = cam.to_coord_velocity(cam.pixel_dir(i_left, j), true);
        Vec3 v_right = cam.to_coord_velocity(cam.pixel_dir(i_right, j), true);

        auto res_l = trace_disk_ray(cam.pos, v_left, D, 0.02, true);
        auto res_r = trace_disk_ray(cam.pos, v_right, D, 0.02, true);

        bool both_hit = (res_l.outcome == DiskOutcome::DiskHit) && (res_r.outcome == DiskOutcome::DiskHit);
        double r_diff = abs(res_l.hit_r - res_r.hit_r);
        double r_avg  = 0.5 * (res_l.hit_r + res_r.hit_r);

        double inv_sum   = both_hit ? (1.0 / res_l.g + 1.0 / res_r.g) : 0.0;
        double inv_exact = 2.0 * sqrt(1.0 - 1.0 / D) / sqrt(1.0 - 1.5 / r_avg);

        bool ok = both_hit && (r_diff < 1e-10) && (res_r.g > res_l.g) && (abs(inv_sum - inv_exact) < 1e-9);
        all_ok &= report("Mirrored Doppler sign & sum (e = 10)", ok, inv_sum, inv_exact, 1e-9);
    }

    {
        vector<double> k = make_gaussian_kernel(4.0);
        double sum = 0.0;
        for(double w : k) sum += w;
        double tol = 1e-12;
        all_ok &= report("Gaussian blur kernel sum", abs(sum - 1.0) < tol, sum, 1.0, tol);
    }

    cout << "\nResult: " << (all_ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED") << "\n";
    return all_ok ? 0 : 1;
}
