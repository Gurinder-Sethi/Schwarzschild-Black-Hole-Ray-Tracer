#pragma once

#include <cmath>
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

inline Vec3 accel(const Vec3& x, double h2, bool gravity_on = true) {
    if (!gravity_on) return {0.0, 0.0, 0.0};
    double r2 = norm2(x);
    double r = sqrt(r2);
    double inv_r5 = 1.0 / (r2 * r2 * r);
    return x * (-1.5 * h2 * inv_r5);
}

inline double energy(const Vec3& x, const Vec3& v, double h2) {
    double r2 = norm2(x);
    double r = sqrt(r2);
    return 0.5 * norm2(v) - 0.5 * h2 / (r2 * r);
}

inline void rk4_step(Vec3& x, Vec3& v, double h2, double dl, bool gravity_on = true) {
    Vec3 k1x = v;
    Vec3 k1v = accel(x, h2, gravity_on);

    Vec3 k2x = v + 0.5 * dl * k1v;
    Vec3 k2v = accel(x + 0.5 * dl * k1x, h2, gravity_on);

    Vec3 k3x = v + 0.5 * dl * k2v;
    Vec3 k3v = accel(x + 0.5 * dl * k2x, h2, gravity_on);

    Vec3 k4x = v + dl * k3v;
    Vec3 k4v = accel(x + dl * k3x, h2, gravity_on);

    x += (dl / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
    v += (dl / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
}