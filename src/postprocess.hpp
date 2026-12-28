#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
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

inline HDR blackbody_hdr(double T_obs, double exposure_k = 20.0) {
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

inline RGB tone_map(const HDR& e) {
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

inline HDR star_field_hdr(const Vec3& d) {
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

inline vector<double> make_gaussian_kernel(double sigma) {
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

inline vector<HDR> gaussian_blur(const vector<HDR>& src, int W, int H, double sigma) {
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

inline vector<HDR> composite_with_bloom(const vector<HDR>& disk_hdr, const vector<HDR>& star_hdr, int W, int H, bool bloom_on = true, double threshold = 0.5, double strength = 0.25) {
    const int total = W * H;
    vector<HDR> out(total);

    if(!bloom_on){
        #pragma omp parallel for schedule(static)
        for(int p = 0; p < total; p++) out[p] = disk_hdr[p] + star_hdr[p];
        return out;
    }

    vector<HDR> bright(total);
    #pragma omp parallel for schedule(static)
    for(int p = 0; p < total; p++){
        bright[p] = {
            max(disk_hdr[p].r - threshold, 0.0), max(disk_hdr[p].g - threshold, 0.0), max(disk_hdr[p].b - threshold, 0.0)
        };
    }

    vector<HDR> blur1 = gaussian_blur(bright, W, H, 0.01 * W);
    vector<HDR> blur2 = gaussian_blur(bright, W, H, 0.04 * W);

    #pragma omp parallel for schedule(static)
    for(int p = 0; p < total; p++){
        out[p] = disk_hdr[p] + strength * blur1[p] + strength * blur2[p] + star_hdr[p];
    }
    return out;
}

inline int save_ppm(const string& filename, const vector<HDR>& hdr, const vector<uint8_t>& undecided_mask, int W, int H) {
    filesystem::path p(filename);
    if(p.has_parent_path()) filesystem::create_directories(p.parent_path());

    ofstream ppm(filename);
    if(!ppm) {
        cerr << "Failed to open " << filename << "\n";
        return -1;
    }

    ppm << "P3\n" << W << " " << H << "\n255\n";
    int undecided_count = 0;
    const int total = W * H;
    for(int idx = 0; idx < total; idx++){
        RGB col = tone_map(hdr[idx]);
        if(!undecided_mask.empty() && undecided_mask[idx]){
            col = {255, 0, 255};
            ++undecided_count;
        }
        ppm << col.r << ' ' << col.g << ' ' << col.b << '\n';
    }
    return undecided_count;
}