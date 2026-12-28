#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>
#include "postprocess.hpp"
using namespace std;


struct RenderConfig {
    int W = 800;
    int H = 450;
    double D = 30.0;
    double elev_deg = 10.0;
    double fov_deg = 50.0;
    double eta = 0.02;
    int samples_N = 1;
    double T_peak = 3500.0;
    double exposure_k = 20.0;
    bool stars_on = true;
    bool bloom_on = true;
    double bloom_threshold = 0.5;
    double bloom_strength = 0.25;
};

void render_final(const string& filename, const RenderConfig& cfg) {
    Camera cam(cfg.D, cfg.elev_deg, cfg.fov_deg, cfg.W, cfg.H);
    const int total_pixels = cfg.W * cfg.H;

    vector<HDR> disk_hdr(total_pixels);
    vector<HDR> star_hdr(total_pixels);
    vector<uint8_t> undecided_mask(total_pixels, 0);

    double t_start = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic)
    for(int j = 0; j < cfg.H; j++){
        for(int i = 0; i < cfg.W; i++){
            HDR disk_sum{0.0, 0.0, 0.0};
            HDR star_sum{0.0, 0.0, 0.0};
            bool any_undecided = false;

            for(int b = 0; b < cfg.samples_N; b++){
                double py = j + (b + 0.5) / cfg.samples_N;
                for(int a = 0; a < cfg.samples_N; a++){
                    double px = i + (a + 0.5) / cfg.samples_N;
                    Vec3 n = cam.sample_dir(px, py);
                    Vec3 v0 = cam.to_coord_velocity(n, true);
                    auto res = trace_disk_ray(cam.pos, v0, cam.D, cfg.eta, true);

                    if(res.outcome == DiskOutcome::DiskHit){
                        double T_obs = res.g * cfg.T_peak * disk_temp_norm(res.hit_r);
                        disk_sum += blackbody_hdr(T_obs, cfg.exposure_k);
                    } else if(res.outcome == DiskOutcome::Escaped && cfg.stars_on){
                        star_sum += star_field_hdr(res.final_dir);
                    } else if(res.outcome == DiskOutcome::Undecided) {
                        any_undecided = true;
                    }
                }
            }

            double inv_n2 = 1.0 / (cfg.samples_N * cfg.samples_N);
            int idx = j * cfg.W + i;
            disk_hdr[idx] = disk_sum * inv_n2;
            star_hdr[idx] = star_sum * inv_n2;
            if(any_undecided) undecided_mask[idx] = 1;
        }
    }

    double t_trace = omp_get_wtime();

    vector<HDR> final_hdr(total_pixels);
    if(cfg.bloom_on){
        vector<HDR> bright(total_pixels);
        #pragma omp parallel for schedule(static)
        for(int p = 0; p < total_pixels; p++){
            bright[p] = {
                max(disk_hdr[p].r - cfg.bloom_threshold, 0.0), max(disk_hdr[p].g - cfg.bloom_threshold, 0.0), max(disk_hdr[p].b - cfg.bloom_threshold, 0.0)
            };
        }

        vector<HDR> blur1 = gaussian_blur(bright, cfg.W, cfg.H, 0.01 * cfg.W);
        vector<HDR> blur2 = gaussian_blur(bright, cfg.W, cfg.H, 0.04 * cfg.W);

        #pragma omp parallel for schedule(static)
        for(int p = 0; p < total_pixels; p++){
            final_hdr[p] = disk_hdr[p] + cfg.bloom_strength * blur1[p] + cfg.bloom_strength * blur2[p] + star_hdr[p];
        }
    } else{
        for(int p = 0; p < total_pixels; p++){
            final_hdr[p] = disk_hdr[p] + star_hdr[p];
        }
    }

    double t_post = omp_get_wtime();

    filesystem::create_directories("output");
    ofstream ppm(filename);
    if(!ppm){
        cerr << "Failed to open " << filename << "\n";
        return;
    }

    ppm << "P3\n" << cfg.W << " " << cfg.H << "\n255\n";
    int undecided_count = 0;
    for(int p = 0; p < total_pixels; p++){
        RGB col = tone_map(final_hdr[p]);
        if(undecided_mask[p]){
            col = {255, 0, 255};
            ++undecided_count;
        }
        ppm << col.r << ' ' << col.g << ' ' << col.b << '\n';
    }

    double t_end = omp_get_wtime();
    cout << fixed << setprecision(2);
    cout << "Wrote " << filename << " (" << cfg.W << "x" << cfg.H << ", N=" << cfg.samples_N << ", threads=" << omp_get_max_threads() << ") | trace: " << (t_trace - t_start) << " s" << ", bloom: " << (t_post - t_trace) << " s" << ", total: " << (t_end - t_start) << " s";
    if(undecided_count > 0){
        cout << " (warning : " << undecided_count << " undecided pixels)";
    }
    cout << "\n";
}

void run_blur_test() {
    cout << "=== Experiment C: Gaussian Blur Impulse Test ===\n";
    const int S = 101;
    const int cx = S / 2, cy = S / 2;
    const double sigma = 4.0;

    vector<HDR> impulse(S * S, {0.0, 0.0, 0.0});
    impulse[cy * S + cx] = {1.0, 1.0, 1.0};

    vector<HDR> blurred = gaussian_blur(impulse, S, S, sigma);

    double sum = 0.0;
    for(const auto& px : blurred) sum += px.r;

    auto at = [&](int dx , int dy) { return blurred[(cx + dy) * S + (cx + dx)].r; };
    cout << fixed << setprecision(10);
    cout << "Total sum (should be 1.0)    : " << sum << "\n";
    cout << "Peak at (0, 0)               : " << at(0, 0) << "\n";
    cout << "Axis symmetry at r = 5:\n";
    cout << "  (+5, 0) = " << at(5, 0) << "   (-5, 0) = " << at(-5, 0) << "\n";
    cout << "  (0, +5) = " << at(0, 5) << "   (0, -5) = " << at(0, -5) << "\n";
    cout << "Roundness check at r = 5:\n";
    cout << "  (+3, +4) = " << at(3, 4) << "   |(+5, 0) - (+3, +4)| = " << scientific << setprecision(2) << abs(at(5, 0) - at(3, 4)) << "\n";
}

int main(int argc, char* argv[]) {
    string mode = (argc > 1) ? argv[1] : "all";
    
    if(mode == "a" || mode == "all"){
        cout << "=== Experiment A: Exact Match Check vs doppler_e10.ppm ===\n";
        RenderConfig cfg;
        cfg.samples_N = 1;
        cfg.stars_on = false;
        cfg.bloom_on = false;
        render_final("output/final_check_e10.ppm", cfg);
    }

    if(mode == "b"){
        cout << "=== Experiment B: OpenMP Speedup Timing ===\n";
        RenderConfig cfg;
        cfg.samples_N = 1;
        cfg.stars_on = true;
        cfg.bloom_on = true;
        render_final("output/final_bench_e10.ppm", cfg);
    }

    if(mode == "c" || mode == "all"){
        run_blur_test();
    }

    if(mode == "d" || mode == "all"){
        cout << "\n=== Experiment D: Supersampling (N=1 vs N=4 at 800x450) ===\n";
        RenderConfig cfg;
        cfg.stars_on = true;
        cfg.bloom_on = true;

        cfg.samples_N = 1;
        render_final("output/final_preview_800_n1.ppm", cfg);

        cfg.samples_N = 4;
        render_final("output/final_preview_800_n4.ppm", cfg);
    }

    if(mode == "e"){
        cout << "\n=== Experiment E: Final 1920x1080 N=4 Hero Render ===\n";
        RenderConfig cfg;
        cfg.W = 1920;
        cfg.H = 1080;
        cfg.samples_N = 4;
        cfg.stars_on = true;
        cfg.bloom_on = true;
        render_final("output/blackhole_1080p.ppm", cfg);
    }

    return 0;
}