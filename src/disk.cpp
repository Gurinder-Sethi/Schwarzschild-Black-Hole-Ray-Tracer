#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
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

        Vec3 pixel_dir(int i, int j) const {
            double s = (2.0 * (i + 0.5) / W - 1.0) * half_tan;
            double t = (1.0 - 2.0 * (j + 0.5) / H) * half_tan * aspect;
            return normalise(s * right + t * up + forward);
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
};

DiskRayResult trace_disk_ray(Vec3 x0, Vec3 v0, double eta, bool gravity_on = true, double r_in = 3.0, double r_out = 12.0, int max_steps = 50000, double escape_r = 1000.0) {
    Vec3 x = x0;
    Vec3 v = v0;
    double h2 = norm2(cross(x0, v0));
    double r_esc = max(escape_r, norm(x0));
    int m = 0;

    for(int step = 0; step < max_steps; step++){
        Vec3 x_old = x;
        double dl = eta * norm(x_old);

        rk4_step(x, v, h2, dl, gravity_on);

        if((x_old.y > 0.0 && x.y <= 0.0) || (x_old.y < 0.0 && x.y >= 0.0)){
            ++m;
            double f = x_old.y / (x_old.y - x.y);
            Vec3 x_hit = x_old + f * (x - x_old);
            double r_hit = norm(x_hit);

            if(r_hit >= r_in && r_hit <= r_out){
                return {DiskOutcome::DiskHit, r_hit, x_hit, m};
            }
        }

        double r = norm(x);
        if(gravity_on && r < 1.0){
            return {DiskOutcome::Captured, 0.0, x, m};
        }
        if(r > r_esc && dot(x, v) > 0.0){
            return {DiskOutcome::Escaped, 0.0, x, m};
        }
    }

    return {DiskOutcome::Undecided, 0.0, x, m};
}

double disk_temp_norm(double r, double r_in = 3.0) {
    if(r <= r_in) return 0.0;
    auto T_raw = [&](double rad){
        return pow(rad, -0.75) * pow(1.0 - sqrt(r_in / rad), 0.25);
    };
    const double r_peak = (49.0 / 36.0) * r_in;
    return clamp(T_raw(r) / T_raw(r_peak), 0.0, 1.0);
}

RGB disk_colour(double u) {
    u = clamp(u, 0.0, 1.0);
    struct Stop { double pos; double r, g, b;};
    const Stop stops[] = {
        {0.00, 35.0, 0.0, 0.0}, {0.35, 190.0, 35.0, 0.0}, {0.65, 255.0, 130.0, 10.0}, {0.88, 255.0, 230.0, 85.0}, {1.00, 255.0, 255.0, 255.0}
    };
    for(int k = 0; k < 4; k++){
        if(u <= stops[k + 1].pos) {
            double t = (u - stops[k].pos) / (stops[k + 1].pos - stops[k].pos);
            int r = static_cast<int>(round(stops[k].r + t * (stops[k + 1].r - stops[k].r)));
            int g = static_cast<int>(round(stops[k].g + t * (stops[k + 1].g - stops[k].g)));
            int b = static_cast<int>(round(stops[k].b + t * (stops[k + 1].b - stops[k].b)));
            return {r, g, b};
        }
    }
    return {255, 255, 255};
}

RGB crossing_colour(int m) {
    if(m == 1) return {255, 150, 35};
    if(m == 2) return {45, 195, 255};
    return {85, 255, 95};
}

void render_disk(const string& filename, const Camera& cam, double eta, bool gravity_on, bool colour_by_m = false) {
    filesystem::create_directories("output");
    ofstream ppm(filename);
    if(!ppm){
        cerr << "Failed to open " << filename << "\n";
        return;
    }

    ppm << "P3\n" << cam.W << " " << cam.H << "\n255\n";

    int undecided_count = 0;
    for(int j = 0; j < cam.H; j++){
        for(int i = 0; i < cam.W; i++){
            Vec3 n = cam.pixel_dir(i, j);
            Vec3 v0 = cam.to_coord_velocity(n , gravity_on);
            auto res = trace_disk_ray(cam.pos, v0, eta, gravity_on);

            RGB col{0, 0, 0};
            if(res.outcome == DiskOutcome::DiskHit){
                col = colour_by_m ? crossing_colour(res.crossings) : disk_colour(disk_temp_norm(res.hit_r));
            } else if(res.outcome == DiskOutcome::Undecided){
                col = {255, 0, 255};
                ++undecided_count;
            }
            ppm << col.r << ' ' << col.g << ' ' << col.b << '\n';
        }
    }

    cout << "Wrote " << filename;
    if(undecided_count > 0){
        cout << " (warning: " << undecided_count << " undecided rays)";
    }
    cout << "\n";
}

int main() {
    const double D = 30.0;
    const double FOV = 50.0;
    const int W = 800;
    const int H = 450;
    const double eta = 0.02;

    cout << "=== Experiment A: Flat-Space Hit Verification (e = 10 deg) ===\n";
    Camera cam_10(D, 10.0, FOV, W, H);
    const vector<pair<int, int>> test_pixels = {
        {250, 225}, {300, 235}, {400, 250}, {520, 215}
    };
    cout << scientific << setprecision(3);
    for(auto [i, j] : test_pixels){
        Vec3 n = cam_10.pixel_dir(i, j);
        auto res = trace_disk_ray(cam_10.pos, n, eta, false);
        if(res.outcome == DiskOutcome::DiskHit){
            double t_exact = -cam_10.pos.y /n.y;
            Vec3 x_exact = cam_10.pos + t_exact * n;
            double err = norm(res.hit_pos - x_exact);
            cout << "Pixel (" << i << ", " << j << ") r_hit = " << fixed << setprecision(4) << res.hit_r << "  |x_hit - x_exact| " << scientific << setprecision(2) << err << "\n";
        } else{
            cout << "Pixel (" << i << ", " << j << ") did not hit disk\n";
        }
    }
    render_disk("output/disk_flat_e10.ppm", cam_10, eta, false, false);

    cout << "\n=== Experiment B: Main Accretion Disk (e = 10 deg) ===\n";
    render_disk("output/disk_gr_e10.ppm", cam_10, eta, true, false);

    cout << "\n=== Experiment C: Face-On Inner Edge Size (e = 89.9 deg) ===\n";
    {
        Camera cam_face(D, 89.9, FOV, W, H);
        double lo = 0.0;
        double hi = 0.5 * PI;
        for(int iter = 0; iter < 50; iter++){
            double mid = 0.5 * (lo + hi);
            Vec3 n = cos(mid) * cam_face.forward + sin(mid) * cam_face.right;
            Vec3 v0 = cam_face.to_coord_velocity(n, true);
            auto res = trace_disk_ray(cam_face.pos, v0, eta, true, 0.0, 1e9);
            if(res.outcome == DiskOutcome::Captured || res.hit_r < 3.0){
                lo = mid;
            } else{
                hi = mid;
            }
        }
        double alpha_gr = 0.5 * (lo + hi) * 180.0 / PI;
        double alpha_flat = atan(3.0 / D) * 180.0 / PI;
        cout << fixed << setprecision(3);
        cout << "GR face-on angle for r = 3   : " << alpha_gr << " deg\n";
        cout << "Flat-space atan(3/30)        : " << alpha_flat << " deg\n";
    }

    cout << "\n=== Experiment D: Crossing Map (e = 10 deg) ===\n";
    render_disk("output/disk_crossings_e10.ppm", cam_10, eta, true, true);

    cout << "\n=== Experiment E: Tilt Series ===\n";
    for(double elev : {5.0, 30.0, 60.0}){
        Camera cam_e(D, elev, FOV, W, H);
        string name = "output/disk_gr_e" + to_string(static_cast<int>(elev)) + ".ppm";
        render_disk(name, cam_e, eta, true, false);
    }

    return 0;
}