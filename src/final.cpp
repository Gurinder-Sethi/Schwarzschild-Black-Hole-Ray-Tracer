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
#include "disk.hpp"
using namespace std;

struct HDR {
    double r = 0.0, g = 0.0, b = 0.0;

    HDR operator+(const HDR& o) const { return {r + o.r, g + o.g, b + o.b} ;}
    HDR operator*(double s) const { return {r *s, g * s, b * s} ;}
    HDR& operator+=(const HDR& o) {r += o.r; g += o.g; b += o.b; return *this;}
};

inline HDR operator*(double s, const HDR& c) { return c * s; }

HDR blackbody_hdr(double T_obs, double exposure_k = 20.0) {
    if(T_obs < 300.0) return {0.0, 0.0, 0.0};

    const double wavelengths[3] = {610e-9, 550e-9, 465e-9};
    double e[3];
    for(int ch = 0; ch < 3; ch++){
        double a = 0.014388 / wavelengths[ch];
        double c = (exp(a / 6500.0) - 1.0) / (exp(a / T_obs) - 1.0);
        e[ch] = exposure_k * c;
    }
    return {e[0], e[1], e[2]};
}

RGB tone_map(const HDR& e) {
    auto map_ch = [](double v) {
        double mapped = pow(1.0 - exp(-max(v, 0.0)), 1.0 / 2.2);
        return static_cast<int>(round(255.0 * clamp(mapped, 0.0, 1.0)));
    };
    return {map_ch(e.r), map_ch(e.g), map_ch(e.b)};
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double hash_unit(int it, int ip, uint64_t salt) {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it)) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(ip));
    uint64_t h = splitmix64(key ^ salt);
    return (h >> 11) * (1.0 / 9007199254740992.0);
}

HDR star_field_hdr(const Vec3& d) {
    double theta = acos(clamp(d.y, -1.0, 1.0));
    double phi = atan2(d.x, d.z);
    if(phi < 0.0) phi += 2.0 * PI;

    const double deg = PI / 180.0;
    const double star_radius = 0.06 * deg;
    int it0 = clamp(static_cast<int>(floor(theta / deg)), 0, 179);
    int ip0 = static_cast<int>(floor(phi / deg)) % 360;

    HDR total{0.0, 0.0, 0.0};

    for(int dit = -1; dit <= 1; dit++){
        int it = it0 + dit;
        if(it < 0 || it >= 180) continue;
        double sin_th = sin((it + 0.5) * deg);

        for(int dip = -1; dip <= 1; dip++){
            int ip = (ip0 + dip + 360) % 360;

            if(hash_unit(it, ip, 1) >= 0.12 * sin_th) continue;

            double st_theta = (it + hash_unit(it, ip, 2)) * deg;
            double st_phi = (ip + hash_unit(it, ip, 3)) * deg;
            Vec3 star_dir{
                sin(st_theta) * sin(st_phi), cos(st_theta), sin(st_theta) * cos(st_phi)
            };

            double ang = acos(clamp(dot(d, star_dir), -1.0, 1.0));
            if(ang < star_radius){
                double u_bright = hash_unit(it, ip, 4);
                double u_tint = hash_unit(it, ip, 5);

                double bright = 0.25 + 3.25 * pow(u_bright, 3.0);
                double profile = exp(-2.5 * (ang / star_radius) * (ang / star_radius));

                HDR tint{
                    0.82 + 0.18 * u_tint, 0.90 + 0.10 * (1.0 - abs(2.0 * u_tint - 1.0)), 1.00 - 0.28 * u_tint
                };
                total += (bright * profile) * tint;
            }
        }
    }
    return total;
}

vector<double> make_gaussian_kernel(double sigma) {
    int radius = max(1, static_cast<int>(ceil(3.0 * sigma)));
    vector<double> k(2 * radius + 1);
    double sum = 0.0;
    for(int dx = -radius; dx <= radius; dx++){
        double w = exp(-0.5 * (dx * dx) / (sigma * sigma));
        k[dx + radius] = w;
        sum += w;
    }
    for(double& w : k) w /= sum;
    return k;
}

vector<HDR> gaussian_blur(const vector<HDR>& src, int W, int H, double sigma) {
    vector<double> k = make_gaussian_kernel(sigma);
    int radius = static_cast<int>(k.size()) / 2;

    vector<HDR> tmp(W * H);
    vector<HDR> dst(W * H);

    #pragma omp parallel for schedule(static)
    for(int j = 0; j < H; j++){
        for(int i = 0; i < W; i++){
            HDR acc{0.0, 0.0, 0.0};
            for(int dx = -radius; dx <= radius; dx++){
                int sx = clamp(i + dx, 0, W - 1);
                acc += k[dx + radius] * src[j * W + sx];
            }
            tmp[j * W + i] = acc;
        }
    }

    #pragma omp parallel for schedule(static)
    for(int j = 0; j < H; j++){
        for(int i = 0; i < W; i++){
            HDR acc{0.0, 0.0, 0.0};
            for(int dy = -radius; dy <= radius; dy++){
                int sy = clamp(j + dy, 0, H - 1);
                acc += k[dy + radius] * tmp[sy * W + i];
            }
            dst[j * W + i] = acc;
        }
    }

    return dst;
}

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