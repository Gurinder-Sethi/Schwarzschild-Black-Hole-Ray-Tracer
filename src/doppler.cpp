#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <limits>
#include "disk.hpp"
using namespace std;

RGB blackbody_colour(double T_obs, double exposure_k = 20.0) {
    if(T_obs < 300.0) return {0, 0, 0};

    const double wavelengths[3] = {610e-9, 550e-9, 465e-9};
    int rgb[3];

    for(int ch = 0; ch < 3; ch++){
        double a = 0.014388 / wavelengths[ch];
        double c = (exp(a / 6500.0) - 1.0) / (exp(a / T_obs) - 1.0);
        double mapped = pow(1.0 - exp(-exposure_k * c), 1.0 / 2.2);
        rgb[ch] = static_cast<int>(round(255.0 * clamp(mapped, 0.0, 1.0)));
    }

    return {rgb[0], rgb[1], rgb[2]};
}

RGB g_map_colour(double g) {
    if(g >= 1.0){
        double t = clamp((g - 1.0) / 0.5, 0.0, 1.0);
        int r = static_cast<int>(round(255.0 * (1.0 - t) + 20.0 * t));
        int gr = static_cast<int>(round(255.0 * (1.0 - t) + 70.0 * t));
        int b = static_cast<int>(round(255.0 * (1.0 - t) + 235.0 * t));
        return {r, gr, b};
    } else{
        double t = clamp((1.0 - g) / 0.5, 0.0, 1.0);
        int r = static_cast<int>(round(255.0 * (1.0 - t) + 210.0 * t));
        int gr = static_cast<int>(round(255.0 * (1.0 - t) + 25.0 * t));
        int b = static_cast<int>(round(255.0 * (1.0 - t) + 25.0 * t));
        return {r, gr, b};
    }
}

enum class RenderMode { BlackBody, GMap};

struct RenderStats {
    double min_g_m1 = numeric_limits<double>::infinity();
    double max_g_m1 = -numeric_limits<double>::infinity();
    double flux_left = 0.0;
    double flux_right = 0.0;
    int undecided_count = 0;
};

RenderStats render_doppler(const string& filename, const Camera& cam, double eta, RenderMode mode, double T_peak = 3500.0, double exposure_k = 20.0) {
    filesystem::create_directories("output");
    ofstream ppm(filename);
    RenderStats stats;
    if(!ppm){
        cerr << "Failed to open " << filename << "\n";
        return stats;
    }

    ppm << "P3\n" << cam.W << " " << cam.H << "\n255\n";

    for(int j = 0; j < cam.H; j++){
        for(int i = 0; i < cam.W; i++){
            Vec3 n = cam.pixel_dir(i, j);
            Vec3 v0 = cam.to_coord_velocity(n , true);
            auto res = trace_disk_ray(cam.pos, v0, cam.D, eta, true);

            RGB col{0, 0, 0};
            if(res.outcome == DiskOutcome::DiskHit){
                double T_norm = disk_temp_norm(res.hit_r);
                double T_obs = res.g * T_peak * T_norm;

                if(res.crossings == 1){
                    stats.min_g_m1 = min(stats.min_g_m1, res.g);
                    stats.max_g_m1 = max(stats.max_g_m1, res.g);
                }

                double flux = pow(res.g * T_norm, 4.0);
                if(i < cam.W / 2){
                    stats.flux_left += flux;
                } else{
                    stats.flux_right += flux;
                }

                col = (mode == RenderMode::GMap) ? g_map_colour(res.g) : blackbody_colour(T_obs, exposure_k);
            } else if(res.outcome == DiskOutcome::Undecided){
                col = {255, 0, 255};
                ++stats.undecided_count;
            }
            ppm << col.r << ' ' << col.g << ' ' << col.b << '\n';
        }
    }

    cout << "Wrote " << filename;
    if(stats.undecided_count > 0){
        cout << " (warning: " << stats.undecided_count << " undecided rays)";
    }
    cout << "\n";
    return stats;
}

int main() {
    const double D = 30.0;
    const double FOV = 50.0;
    const int W = 800;
    const int H = 450;
    const double eta = 0.02;
    const double T_peak = 3500.0;
    const double exposure_k = 20.0;

    Camera cam_10(D, 10.0, FOV, W, H);

    cout << "=== Experiment A: Centre Column Check (e = 10 deg, s = 0) ===\n";
    cout << fixed << setprecision(4);
    for(double deg_above : {-7.0, -5.0, 5.0, 7.0, 9.0}){
        double ang = deg_above * PI / 180.0;
        Vec3 n = cos(ang) * cam_10.forward + sin(ang) * cam_10.up;
        Vec3 v0 = cam_10.to_coord_velocity(n, true);
        double lam = photon_lambda(cam_10.pos, v0, D);
        auto res = trace_disk_ray(cam_10.pos, v0, D, eta, true);

        if(res.outcome == DiskOutcome::DiskHit){
            double g_exact = sqrt(1.0 - 1.5 / res.hit_r) / sqrt(1.0 - 1.0 / D);
            cout << setw(5) << setprecision(1) << deg_above << " deg above: " << "r = " << setprecision(4) << res.hit_r << ", lambda = " << scientific << setprecision(2) << lam << fixed << setprecision(4) << ", g = " << res.g << ", analytic = " << g_exact << "\n";
        } else{
            cout << setw(5) << setprecision(1) << deg_above << " deg above: no disk hit\n";
        }
    }

    cout << "\n=== Experiments B, C, D: Rendering & Measurements ===\n";
    render_doppler("output/doppler_gmap_e10.ppm", cam_10, eta, RenderMode::GMap);
    RenderStats stats_10 = render_doppler("output/doppler_e10.ppm", cam_10, eta, RenderMode::BlackBody, T_peak, exposure_k);

    cout << fixed << setprecision(4);
    cout << "\n=== Experiment B: Range of g (m = 1, e = 10 deg) ===\n";
    cout << "min g = " << stats_10.min_g_m1 << ", max g = " << stats_10.max_g_m1 << "\n";

    cout << "\n=== Experiment C: Lopsidedness (e = 10 deg) ===\n";
    cout << setprecision(3);
    cout << "right / left flux ratio = " << (stats_10.flux_right / stats_10.flux_left) << "\n";

    cout << "\n=== Experiment D: Additional Inclinations ===\n";
    for (double elev : {5.0, 30.0}) {
        Camera cam_e(D, elev, FOV, W, H);
        string name = "output/doppler_e" + to_string(static_cast<int>(elev)) + ".ppm";
        render_doppler(name, cam_e, eta, RenderMode::BlackBody, T_peak, exposure_k);
    }

    return 0;
}