#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>
#include "postprocess.hpp"
using namespace std;

string frame_path(const string& prefix, int idx) {
    ostringstream oss;
    oss << "output/frames/" << prefix << "_" << setw(4) << setfill('0') << idx << ".ppm";
    return oss.str();
}

void run_shapiro_check(double eta = 0.02) {
    cout << "=== Experiment A: Shapiro Delay Check (r = 30 -> < 3) ===\n";
    const double r1 = 30.0;
    Vec3 x0{0.0, 0.0, -r1};
    Vec3 v0{0.0, 0.0, 1.0};

    auto res = trace_disk_ray(x0, v0, r1, eta, true, 0.0, 0.0, 50000, 1000.0, 3.0);
    double r2 = res.hit_r;
    double t_exact = (r1 - r2) + log((r1 - 1.0) / (r2 - 1.0));

    cout << fixed << setprecision(6);
    cout << "Stopped at r2 = " << r2 << "\n";
    cout << "Measured dt   = " << res.delay << "\n";
    cout << "Exact formula = " << t_exact << "\n";
    cout << "Abs error     = " << scientific << setprecision(3) << abs(res.delay - t_exact) << "\n\n";
}

struct SampleHit {
    double r = 0.0;
    double phi = 0.0;
    double g = 0.0;
    double delay = 0.0;
    int m = 0;
    uint8_t is_hit = 0;
};

void run_hotspot(int W, int H, int N, int num_frames, bool write_frames) {
    const double D = 30.0;
    const double elev_deg = 20.0;
    const double fov_deg = 50.0;
    const double eta = 0.02;
    const double T_peak = 3500.0;
    const double exposure_k = 20.0;

    const double r0 = 5.0;
    const double A = 0.6;
    const double sigma = 0.5;
    const double inv_2sig2 = 1.0 / (2.0 * sigma * sigma);
    const double omega = 1.0 / sqrt(2.0 * r0 * r0 * r0);
    const double period = 2.0 * PI / omega;

    Camera cam(D, elev_deg, fov_deg, W, H);
    const int total_pixels = W * H;
    const int n2 = N * N;

    vector<SampleHit> hits(static_cast<size_t>(total_pixels) * n2);
    vector<HDR> star_hdr(total_pixels);
    vector<uint8_t> undecided_mask(total_pixels, 0);

    cout << "=== Pre-tracing Hot Spot Camera (" << W << "x" << H << ", N=" << N << ", e=" << elev_deg << " deg) ===\n";
    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic)
    for(int j = 0; j < H; j++){
        for(int i = 0; i < W; i++){
            HDR star_sum{0.0, 0.0, 0.0};
            bool any_undecided = false;
            int pidx = j * W + i;

            for(int b = 0; b < N; b++){
                double py = j + (b + 0.5) / N;
                for(int a = 0; a < N; a++){
                    double px = i + (a + 0.5) / N;
                    Vec3 n = cam.sample_dir(px, py);
                    Vec3 v0 = cam.to_coord_velocity(n, true);
                    auto res = trace_disk_ray(cam.pos, v0, D, eta, true);

                    size_t sidx = static_cast<size_t>(pidx) * n2 + (b * N + a);
                    if(res.outcome == DiskOutcome::DiskHit){
                        double phi = atan2(-res.hit_pos.z, res.hit_pos.x);
                        hits[sidx] = {res.hit_r, phi, res.g, res.delay, res.crossings, 1};
                    } else if(res.outcome == DiskOutcome::Escaped){
                        star_sum += star_field_hdr(res.final_dir);
                    } else if(res.outcome == DiskOutcome::Undecided){
                        any_undecided = true;
                    }
                }
            }

            star_hdr[pidx] = star_sum * (1.0 / n2);
            if(any_undecided) undecided_mask[pidx] = 1;
        }
    }

    double t_traced = omp_get_wtime();
    cout << fixed << setprecision(2) << "Pre-trace done in " << (t_traced - t0) << " s\n";

    double min_d1 = numeric_limits<double>::infinity(), max_d1 = -numeric_limits<double>::infinity();
    double min_d2 = numeric_limits<double>::infinity(), max_d2 = -numeric_limits<double>::infinity();
    for(const auto& s : hits){
        if(!s.is_hit) continue;
        if(s.m == 1){ min_d1 = min(min_d1, s.delay); max_d1 = max(max_d1, s.delay); }
        if(s.m == 2){ min_d2 = min(min_d2, s.delay); max_d2 = max(max_d2, s.delay); }
    }
    cout << "\n=== Experiment B: Light Travel Delays (e = 20 deg) ===\n";
    cout << fixed << setprecision(2);
    cout << "m = 1 delay range: " << min_d1 << " to " << max_d1 << "\n";
    cout << "m = 2 delay range: " << min_d2 << " to " << max_d2 << "\n";

    vector<double> flux_delay(num_frames, 0.0);
    vector<double> flux_nodelay(num_frames, 0.0);
    vector<HDR> disk_hdr(total_pixels);
    
    cout << "\n=== Shading " << num_frames << " Hot Spot Frames (P = " << setprecision(3) << period << " r_s/c) ===\n";

    for(int f = 0; f < num_frames; f++){
        double t = f * (period / num_frames);
        double total_f_delay = 0.0;
        double total_f_nodelay = 0.0;

        #pragma omp parallel for schedule(static) reduction(+:total_f_delay, total_f_nodelay)
        for(int pidx = 0; pidx < total_pixels; ++pidx){
            HDR disk_sum{0.0, 0.0, 0.0};
            double f_del_sum = 0.0;
            double f_nodel_sum = 0.0;

            for(int k = 0; k < n2; k++){
                const SampleHit& s = hits[static_cast<size_t>(pidx) * n2 + k];
                if(!s.is_hit) continue;

                double base_T = disk_temp_norm(s.r);

                double phi_spot_d = omega * (t - s.delay);
                double d2_d = s.r * s.r + r0 * r0 - 2.0 * s.r * r0 * cos(s.phi - phi_spot_d);
                double T_norm_d = base_T * (1.0 + A * exp(-d2_d * inv_2sig2));
                f_del_sum += pow(s.g * T_norm_d, 4.0);

                double phi_spot_nd = omega * t;
                double d2_nd = s.r * s.r + r0 * r0 - 2.0 * s.r * r0 * cos(s.phi - phi_spot_nd);
                double T_norm_nd = base_T * (1.0 + A * exp(-d2_nd * inv_2sig2));
                f_nodel_sum += pow(s.g * T_norm_nd, 4.0);

                if(write_frames){
                    disk_sum += blackbody_hdr(s.g * T_peak * T_norm_d, exposure_k);
                }
            }

            double inv_n2 = 1.0 / n2;
            total_f_delay += f_del_sum * inv_n2;
            total_f_nodelay += f_nodel_sum * inv_n2;
            if(write_frames) disk_hdr[pidx] = disk_sum * inv_n2;
        }

        flux_delay[f] = total_f_delay;
        flux_nodelay[f] = total_f_nodelay;

        if(write_frames){
            vector<HDR> final_hdr = composite_with_bloom(disk_hdr, star_hdr, W, H, true);
            save_ppm(frame_path("spot", f), final_hdr, undecided_mask, W, H);
            if((f + 1) % 20 == 0 || f == num_frames - 1){
            cout << "  Rendered spot frame " << (f + 1) << "/" << num_frames << "\n";
            }
        }
    }

    filesystem::create_directories("output");
    ofstream csv("output/lightcurve.csv");
    csv << "frame,t,t_over_P,flux_delay,flux_nodelay\n";
    csv << fixed << setprecision(6);
    for(int f = 0; f < num_frames; f++){
        double t = f * (period / num_frames);
        csv << f << "," << t << "," << (static_cast<double>(f) / num_frames) << "," << flux_delay[f] << "," << flux_nodelay[f] << "\n";
    }

    auto [min_d, max_d] = minmax_element(flux_delay.begin(), flux_delay.end());
    auto [min_nd, max_nd] = minmax_element(flux_nodelay.begin(), flux_nodelay.end());
    cout << "\n=== Experiment C: Light Curve Max/Min ===\n";
    cout << fixed << setprecision(4);
    cout << "With delay    max/min = " << (*max_d / *min_d) << "\n";
    cout << "Without delay max/min = " << (*max_nd / *min_nd) << "\n";
    cout << "Wrote output/lightcurve.csv\n";
}

void run_flight(int W, int H, int N, int num_frames) {
    const double D = 30.0;
    const double fov_deg = 50.0;
    const double eta = 0.02;
    const double T_peak = 3500.0;
    const double exposure_k = 20.0;
    const int total_pixels = W * H;
    const int n2 = N * N;
    const int half_frames = num_frames / 2;

    cout << "\n=== Rendering Camera Flight (" << W << "x" << H << ", N=" << N << ", " << num_frames << " frames, " << (half_frames + 1) << " unique) ===\n";
    double t_start = omp_get_wtime();

    for(int f = 0; f <= half_frames; f++){
        double s = static_cast<double>(f) / num_frames;
        double elev = 3.0 + 77.0 * 0.5 * (1.0 - cos(2.0 * PI * s));
        Camera cam(D, elev, fov_deg, W, H);

        vector<HDR> disk_hdr(total_pixels);
        vector<HDR> star_hdr(total_pixels);
        vector<uint8_t> undecided_mask(total_pixels, 0);

        #pragma omp parallel for schedule(dynamic)
        for(int j = 0; j < H; j++){
            for(int i = 0; i < W; i++){
                HDR disk_sum{0.0, 0.0, 0.0};
                HDR star_sum{0.0, 0.0, 0.0};
                bool any_undecided = false;

                for(int b = 0; b < N; b++){
                    double py = j + (b + 0.5) / N;
                    for(int a = 0; a < N; a++){
                        double px = i + (a + 0.5) / N;
                        Vec3 n = cam.sample_dir(px, py);
                        Vec3 v0 = cam.to_coord_velocity(n, true);
                        auto res = trace_disk_ray(cam.pos, v0, D, eta, true);

                        if(res.outcome == DiskOutcome::DiskHit){
                            double T_obs = res.g * T_peak * disk_temp_norm(res.hit_r);
                            disk_sum += blackbody_hdr(T_obs, exposure_k);
                        } else if(res.outcome == DiskOutcome::Escaped){
                            star_sum += star_field_hdr(res.final_dir);
                        } else if(res.outcome == DiskOutcome::Undecided){
                            any_undecided = true;
                        }
                    }
                }

                int pidx = j * W + i;
                disk_hdr[pidx] = disk_sum * (1.0 / n2);
                star_hdr[pidx] = star_sum * (1.0 / n2);
                if(any_undecided) undecided_mask[pidx] = 1;
            }
        }

        vector<HDR> final_hdr = composite_with_bloom(disk_hdr, star_hdr, W, H, true);
        string fname = frame_path("flight", f);
        save_ppm(fname, final_hdr, undecided_mask, W, H);

        int mirror_f = num_frames - f;
        if(mirror_f > half_frames && mirror_f < num_frames){
            filesystem::copy_file(fname, frame_path("flight", mirror_f), filesystem::copy_options::overwrite_existing);
        }
        if((f + 1) % 10 == 0 || f == half_frames){
            cout << fixed << setprecision(1) << "  Unique frame " << (f + 1) << "/" << (half_frames + 1) << " (e = " << elev << " deg, elapsed " << (omp_get_wtime() - t_start) << " s)\n";
        }
    }
}

int main(int argc, char* argv[]) {
    string mode = (argc > 1) ? argv[1] : "check";

    if(mode == "check"){
        run_shapiro_check(0.02);
        run_hotspot(640, 360, 1, 120, false);
    } else if(mode == "spot_test"){
        run_shapiro_check(0.02);
        run_hotspot(640, 360, 1, 120, true);
    } else if(mode == "spot"){
        run_shapiro_check(0.02);
        run_hotspot(1280, 720, 2, 120, true);
    } else if(mode == "flight_test"){
         run_flight(640, 360, 1, 240);
    } else if(mode == "flight"){
        run_flight(1280, 720, 2, 240);
    } else{
        cerr << "Usage: ./animate [check | spot_test | spot | flight_test | flight]\n";
        return 1;
    }

    return 0;
}