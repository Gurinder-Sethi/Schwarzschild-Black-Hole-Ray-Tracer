# Schwarzschild Black Hole Ray Tracer

A general-relativistic ray tracer in C++17 that renders a Schwarzschild black hole, its gravitationally lensed accretion disk, relativistic Doppler beaming, and orbiting hot-spot flares.

![1080p render of a Schwarzschild black hole with a glowing accretion disk and star field](figures/blackhole_1080p.png)

| Orbiting Hot Spot ($r_0 = 5 r_s$) | Inclination Camera Flight ($3^\circ \to 80^\circ$) |
|---|---|
| ![Orbiting hot spot](figures/hotspot.gif) | ![Inclination camera flight](figures/flight.gif) |

## What It Does

- Integrates 3D null geodesics in Schwarzschild spacetime using a 4th-order Runge-Kutta (RK4) solver with adaptive radial stepping.
- Renders a thin Shakura-Sunyaev accretion disk starting at the innermost stable circular orbit (ISCO, $r = 3 r_s$), capturing direct ($m = 1$), secondary ($m = 2$), and photon-ring ($m \ge 3$) images.
- Computes gravitational redshift, relativistic time dilation, and Doppler beaming using a Planck blackbody spectrum with HDR accumulation, two-scale Gaussian bloom, and $N \times N$ supersampling.
- Generates a deterministic, thread-safe background star field and parallelises rendering across CPU cores with OpenMP.
- Produces looping animations of an orbiting hot spot (including Shapiro light-travel delay) and an inclination camera flight, backed by an automated physics test suite.

## The Physics

In geometric units ($G = c = 1$ and Schwarzschild radius $r_s = 2M = 1$), photons follow 3D trajectories governed by the exact central-force form of the Schwarzschild null geodesic equation:

$$\frac{d^2\mathbf{x}}{d\lambda^2} = -\frac{3}{2}\frac{h^2}{r^5}\mathbf{x}, \qquad \mathbf{h} = \mathbf{x} \times \mathbf{v}$$

where $\lambda$ is the affine step parameter and $\mathbf{h}$ is the conserved orbital angular momentum per unit $\lambda$.

A static observer hovering at camera position $\mathbf{x}_0$ (at radius $D = |\mathbf{x}_0|$) measures angles with local proper rulers, whereas Schwarzschild radial coordinates are stretched by $(1 - 1/D)^{-1/2}$. Before tracing, each camera-frame unit direction $\mathbf{n}$ is converted into coordinate velocity along the radial unit vector $\hat{\mathbf{r}} = \mathbf{x}_0 / D$:

$$\mathbf{v}_0 = \mathbf{n} + \left(\sqrt{1 - \frac{1}{D}} - 1\right)(\mathbf{n} \cdot \hat{\mathbf{r}})\,\hat{\mathbf{r}}$$

Gas on circular Keplerian orbits ($\Omega = 1/\sqrt{2r^3}$) emits radiation whose observed-to-emitted frequency ratio $g = \nu_{\text{obs}} / \nu_{\text{em}}$ combines gravitational redshift, transverse time dilation, and Doppler shift:

$$g = \frac{\sqrt{1 - 3/(2r)}}{\sqrt{1 - 1/D}\,(1 - \Omega\xi)}, \qquad \xi = \frac{L_y}{E} = -\frac{(\mathbf{x}_0 \times \mathbf{v}_0)_y}{\sqrt{|\mathbf{v}_0|^2 - h^2/D^3}}$$

where $\xi = L_y / E$ is the photon's conserved axial angular momentum per unit energy. By Liouville's theorem ($I_\nu / \nu^3 = \text{const}$), a thermal blackbody at temperature $T$ is observed as a blackbody at $T_{\text{obs}} = g T$, automatically encoding both colour shift and the $g^4$ bolometric beaming boost.

## Validation

Checks run by `make test`:

| Check | My Result | Exact Value | Error |
|---|---|---|---|
| Critical impact parameter $b_c$ | `2.59807620` | `2.59807621` ($3\sqrt{3}/2$) | `9.66e-09` |
| Shadow radius at $D = 5$ | `0.48336128 rad` | `0.48336128 rad` (Synge 1966) | `1.31e-10` |
| Shadow radius at $D = 20$ | `0.12695533 rad` | `0.12695533 rad` (Synge 1966) | `3.95e-11` |
| Shadow radius at $D = 100$ | `0.02585341 rad` | `0.02585341 rad` (Synge 1966) | `8.65e-12` |
| Energy drift ($b = 3$, fixed $d\lambda = 0.05$) | `1.24e-09` | `0` | `1.24e-09` |
| RK4 order ratio ($b = 5$, $d\lambda = 0.1 / 0.05$) | `15.56` | `16` ($2^4$) | `4.37e-01` |
| Flat-space disk intersection | `2.70e-15` | `0` | `2.70e-15` |
| Radial Shapiro travel time ($r = 30 \to 2.998$) | `29.67675811` | `29.67650428` | `2.54e-04` |
| Centre-column redshift $g$ ($e = 10^\circ$, $7^\circ$ above) | `0.81274915` | `0.81274915` | `0.00e+00` |
| Mirrored Doppler sign & reciprocal sum ($e = 10^\circ$) | `2.55878848` | `2.55878848` ($2\sqrt{1 - 1/D}/\sqrt{1 - 3/(2r)}$) | `0.00e+00` |
| Gaussian blur kernel sum | `1.00000000` | `1` | `1.11e-16` |

## Performance

- OpenMP parallelisation with dynamic row scheduling (`schedule(dynamic)`) achieves a **12.1× ray-tracing speedup** (3.52 s to 0.29 s; **9.7× end-to-end** including bloom and PPM output, 3.77 s to 0.39 s) on 16 threads (10 cores) of a 13th Gen Intel(R) Core(TM) i7-13620H (median of 5 runs each at 800×450, $N = 1$).
- For the orbiting hot-spot animation, rays are pre-traced once and shaded per frame, turning a multi-minute render into seconds.


## Build and Run

Requires `g++` (C++17 with OpenMP), `make`, `python3`, and `ffmpeg` for videos and GIFs.

```bash
# Install Python dependencies
pip install -r requirements.txt

# Build all executables into build/
make

# Build and run the physics test suite
make test

# Render the 1920x1080 hero image (N = 4 supersampling, stars, bloom)
./build/final e

# Render the orbiting hot-spot frames and encode MP4
./build/animate spot
ffmpeg -y -framerate 30 -i output/frames/spot_%04d.ppm -c:v libx264 -crf 18 -pix_fmt yuv420p figures/hotspot.mp4

# Convert the MP4 to a looping GIF
ffmpeg -y -i figures/hotspot.mp4 -vf "fps=15,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" figures/hotspot.gif

# Convert PPM outputs to PNG
python3 scripts/ppm_to_png.py

# Clean build artifacts
make clean
```

## Limitations

- Non-rotating (Schwarzschild) spacetime only; black hole spin (Kerr metric) and frame-dragging are not modelled.
- The accretion disk is geometrically infinitely thin ($y = 0$) and optically opaque, with no vertical thickness or radiative transfer through plasma.
- The radial temperature profile uses the Newtonian Shakura-Sunyaev form rather than the full relativistic Novikov-Thorne emissivity.
- The peak disk temperature is set to 3500 K for visual clarity in the visible band; real astrophysical accretion disks are much hotter ($10^5$ to $10^7$ K) and radiate mainly in the ultraviolet and X-rays.
- Background stars are lensed in direction only, without gravitational/Doppler redshift or solid-angle lensing magnification.

## References

1. Synge, J. L. (1966). *The Escape of Photons from Gravitationally Intense Stars*. Monthly Notices of the Royal Astronomical Society, 131(3), 463–466. https://doi.org/10.1093/mnras/131.3.463
2. Shakura, N. I., & Sunyaev, R. A. (1973). *Black holes in binary systems. Observational appearance*. Astronomy & Astrophysics, 24, 337–355.
3. Luminet, J.-P. (1979). *Image of a spherical black hole with thin accretion disk*. Astronomy & Astrophysics, 75, 228–235.
4. GRAVITY Collaboration: Abuter, R., et al. (2018). *Detection of orbital motions near the last stable circular orbit of the massive black hole SgrA\**. Astronomy & Astrophysics, 618, L10. https://doi.org/10.1051/0004-6361/201834294

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
