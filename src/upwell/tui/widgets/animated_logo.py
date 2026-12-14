"""
3D ASCII Circular Castle with a waving flag.
"""

import argparse
import math
import os
import shutil
import sys
import time

# ==========================================================================
# TUNING & PARAMETERS
# (Adjust these values to customize the castle)
# ==========================================================================

# --- Rendering & Camera ---
NEAR       = 0.25                   # Near clipping plane
VASPECT    = 0.50                   # Char cells are ~2x taller than wide
AMB        = 0.07                   # Ambient light (0.0 to 1.0)
RAMP       = " .:-=+*#%@"           # 10 shading levels for dithering

AZ_BASE    = -0.85                  # Camera azimuth angle (radians)
ELEV_BASE  = math.radians(14.0)     # Camera elevation angle
DIST_BASE  = 42.0                   # Camera distance from center
TARGET     = (0.6, 0.0, 10.5)       # Camera look-at point (X, Y, Z)

# --- Castle Geometry: Radii ---
R_OUTER    = 4.6                    # Outer bailey radius
R_BASE     = 3.8                    # Inner keep base radius
R_SHAFT    = 3.0                    # Main keep shaft radius
R_TOP      = 3.8                    # Flared top radius (upper bailey)

# --- Castle Geometry: Heights (Z-axis) ---
Z_OUTER    = 1.2                    # Outer bailey wall height
Z_BASE     = 2.0                    # Inner keep sloped base height
Z_SHAFT    = 12.0                   # Main keep shaft height
Z_TOP      = 15.0                   # Flared top height

# --- Castle Details: Battlements & Corbes ---
BAILEY_MERLONS     = 40             # Number of outer wall merlons
BAILEY_MERLON_H    = 0.6            # Outer merlon height
BAILEY_MERLON_OUT  = 0.3            # Outer merlon outward depth

TOP_MERLONS        = 28             # Number of top rim merlons
TOP_MERLON_H       = 0.7            # Top merlon height
TOP_MERLON_OUT     = 0.5            # Top merlon outward depth

CORBELS            = 36             # Number of machicolations (corbels)
CORBEL_H           = 0.5            # Corbel height
CORBEL_OUT         = 0.4            # Corbel outward depth

# --- Castle Details: Decorative Bands (Middle Baileys) ---
STONE_BANDS        = (10.5,)        # Z-positions of stone bands (only topmost remaining)
BAND_H             = 1.1            # Height of each band
BAND_OUT           = 0.9            # Outward protrusion

# --- Castle Details: Gate & Windows ---
GATE_W_FRAME       = 0.16           # Half-width of outer gate frame
GATE_W_INNER       = 0.10           # Half-width of inner dark gate
GATE_H_FRAME       = 2.5            # Height of outer gate frame
GATE_H_INNER       = 2.1            # Height of inner dark gate

WINDOW_Z           = (4.2, 5.4, 6.6, 7.8, 9.0, 10.2, 11.4, 13.0, 14.0)
WINDOW_W           = 0.025          # Half-width of arrow slits
WINDOW_H           = 0.6            # Height of arrow slits on shaft
WINDOW_H_TOP       = 0.5            # Height of arrow slits on flared top

# --- Flag & Pole ---
POLE_H             = 20.0           # Total height of flagpole
POLE_R             = 0.25           # Flagpole radius
FINIAL_R           = 0.4            # Decorative top cone radius
FINIAL_H           = 0.5            # Decorative top cone height

FLAG_X0            = 1.0            # X-offset from pole (gap for visibility)
FLAG_LEN           = 5.0            # Length of flag
FLAG_TOP           = 19.8           # Z-position of the top edge of flag
FLAG_H             = 3.0            # Total height of flag
FLAG_NX            = 48             # Subdivisions along length
FLAG_NY            = 24             # Subdivisions along height

# ==========================================================================
# VECTOR HELPERS
# ==========================================================================
def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])

def norm(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if l < 1e-12:
        return (0.0, 0.0, 1.0)
    return (v[0] / l, v[1] / l, v[2] / l)

# ==========================================================================
# GEOMETRY BUILDER
# ==========================================================================
class Builder:
    def __init__(self):
        self.v = []
        self.t = []

    def av(self, p):
        self.v.append(p)
        return len(self.v) - 1

    def tri(self, a, b, c, mode=0):
        self.t.append((a, b, c, mode))

    def quad(self, a, b, c, d, mode=0):
        self.tri(a, b, c, mode)
        self.tri(a, c, d, mode)

    def cyl(self, cx, cy, z0, z1, r, seg=64, cap_top=False):
        r0, r1 = [], []
        for k in range(seg):
            a = 2.0 * math.pi * k / seg
            x = cx + r * math.cos(a)
            y = cy + r * math.sin(a)
            r0.append(self.av((x, y, z0)))
            r1.append(self.av((x, y, z1)))
        for k in range(seg):
            k2 = (k + 1) % seg
            self.quad(r0[k], r0[k2], r1[k2], r1[k])
        if cap_top:
            c = self.av((cx, cy, z1))
            for k in range(seg):
                self.tri(r1[k], r1[(k + 1) % seg], c)

    def frustum(self, cx, cy, z0, z1, r0, r1, seg=64):
        ring0 = []
        ring1 = []
        for k in range(seg):
            a = 2.0 * math.pi * k / seg
            ring0.append(self.av((cx + r0 * math.cos(a), cy + r0 * math.sin(a), z0)))
            ring1.append(self.av((cx + r1 * math.cos(a), cy + r1 * math.sin(a), z1)))
        for k in range(seg):
            k2 = (k + 1) % seg
            self.quad(ring0[k], ring0[k2], ring1[k2], ring1[k])

    def cone(self, cx, cy, zb, r, za, seg=24):
        apex = self.av((cx, cy, za))
        ring = [self.av((cx + r * math.cos(2.0 * math.pi * k / seg),
                         cy + r * math.sin(2.0 * math.pi * k / seg), zb))
                for k in range(seg)]
        for k in range(seg):
            self.tri(ring[k], ring[(k + 1) % seg], apex)

    def poly_box(self, cx, cy, r, a, w_ang, h, dz, d_r):
        pts = []
        for dz_val in (0, h):
            for da, dr in ((-w_ang/2, 0), (w_ang/2, 0), (w_ang/2, d_r), (-w_ang/2, d_r)):
                ang = a + da
                rad = r + dr
                pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang), dz + dz_val))
        
        i = [self.av(p) for p in pts]
        self.quad(i[0], i[1], i[2], i[3])
        self.quad(i[4], i[7], i[6], i[5])
        self.quad(i[0], i[4], i[5], i[1])
        self.quad(i[1], i[5], i[6], i[2])
        self.quad(i[2], i[6], i[7], i[3])
        self.quad(i[3], i[7], i[4], i[0])

    def cyl_patch(self, cx, cy, r, a0, a1, z0, z1, seg=8, mode=2):
        p0, p1 = [], []
        for k in range(seg + 1):
            a = a0 + (a1 - a0) * (k / seg)
            p0.append(self.av((cx + r * math.cos(a), cy + r * math.sin(a), z0)))
            p1.append(self.av((cx + r * math.cos(a), cy + r * math.sin(a), z1)))
        for k in range(seg):
            self.quad(p0[k], p0[k+1], p1[k+1], p1[k], mode)

# ==========================================================================
# STATIC CASTLE GEOMETRY
# ==========================================================================
_STATIC = None

def build_castle():
    b = Builder()
    seg = 64

    # ---- Outer Bailey ----
    b.cyl(0, 0, 0.0, Z_OUTER, R_OUTER, seg)
    b.cyl(0, 0, Z_OUTER, Z_OUTER, R_OUTER, seg, cap_top=True)
    
    for k in range(BAILEY_MERLONS):
        a = 2.0 * math.pi * k / BAILEY_MERLONS
        b.poly_box(0, 0, R_OUTER, a, 2.0 * math.pi / BAILEY_MERLONS * 0.6, 
                   BAILEY_MERLON_H, Z_OUTER, BAILEY_MERLON_OUT)

    # ---- Inner Keep Base (Sloped) ----
    b.frustum(0, 0, Z_OUTER, Z_OUTER + Z_BASE, R_BASE, R_SHAFT, seg)
    
    # ---- Main Keep Shaft ----
    b.cyl(0, 0, Z_OUTER + Z_BASE, Z_SHAFT, R_SHAFT, seg)
    
    # ---- Decorative Stone Bands on Shaft ----
    for z_band in STONE_BANDS:
        # 1. Bottom slope (flares outward from the shaft)
        b.frustum(0, 0, z_band, z_band + BAND_H * 0.3, R_SHAFT, R_SHAFT + BAND_OUT, seg)
        # 2. Vertical outer face (the thick ledge)
        b.cyl(0, 0, z_band + BAND_H * 0.3, z_band + BAND_H * 0.7, R_SHAFT + BAND_OUT, seg)
        # 3. Top slope (tapers back in to the shaft)
        b.frustum(0, 0, z_band + BAND_H * 0.7, z_band + BAND_H, R_SHAFT + BAND_OUT, R_SHAFT, seg)

    # ---- Flared Top ----
    b.frustum(0, 0, Z_SHAFT, Z_TOP, R_SHAFT, R_TOP, seg)
    
    # ---- Top Floor (Cap) ----
    b.cyl(0, 0, Z_TOP, Z_TOP, R_TOP, seg, cap_top=True)

    # ---- Machicolations (Corbels supporting the top) ----
    for k in range(CORBELS):
        a = 2.0 * math.pi * k / CORBELS
        b.poly_box(0, 0, R_SHAFT, a, 2.0 * math.pi / CORBELS * 0.6, 
                   CORBEL_H, Z_SHAFT - 0.5, CORBEL_OUT)

    # ---- Top Merlons (Battlements) ----
    for k in range(TOP_MERLONS):
        a = 2.0 * math.pi * k / TOP_MERLONS
        b.poly_box(0, 0, R_TOP, a, 2.0 * math.pi / TOP_MERLONS * 0.6, 
                   TOP_MERLON_H, Z_TOP, TOP_MERLON_OUT)

    # ---- Flag pole & Finial ----
    b.cyl(0.0, 0.0, Z_TOP, POLE_H, POLE_R, 16)
    b.cone(0.0, 0.0, POLE_H, FINIAL_R, POLE_H + FINIAL_H, 16)

    # ---- Gate (Front) ----
    gate_ang = -math.pi / 2
    b.cyl_patch(0, 0, R_SHAFT + 0.01, gate_ang - GATE_W_FRAME, gate_ang + GATE_W_FRAME, Z_OUTER, Z_OUTER + GATE_H_FRAME, seg=12, mode=0)
    b.cyl_patch(0, 0, R_SHAFT + 0.02, gate_ang - GATE_W_INNER, gate_ang + GATE_W_INNER, Z_OUTER, Z_OUTER + GATE_H_INNER, seg=8, mode=2)
    
    # ---- Windows / Arrow Slits ----
    for i, z in enumerate(WINDOW_Z):
        offset_start = (i * math.pi / 8) if i % 2 == 0 else (math.pi / 4 + i * math.pi / 8)
        for offset in [offset_start + j * (math.pi / 4) for j in range(8)]:
            if z < 5.0 and abs(offset - (3*math.pi/2)) < 0.3:
                continue
            
            if z <= Z_SHAFT:
                b.cyl_patch(0, 0, R_SHAFT + 0.02, offset - WINDOW_W, offset + WINDOW_W, 
                            z, z + WINDOW_H, seg=4)
            else:
                b.cyl_patch(0, 0, R_TOP + 0.02, offset - WINDOW_W, offset + WINDOW_W, 
                            z, z + WINDOW_H_TOP, seg=4)

    return b.v, b.t

# ==========================================================================
# THE WAVING 3D FLAG
# ==========================================================================
def add_flag(verts, tris, t):
    base = len(verts)
    for i in range(FLAG_NX + 1):
        u = i / FLAG_NX
        for j in range(FLAG_NY + 1):
            v = j / FLAG_NY
            
            x = FLAG_X0 + u * FLAG_LEN
            z = FLAG_TOP - v * FLAG_H + 0.12 * math.sin(5.0 * u - t * 4.0) * u
            y = (0.7 * math.sin(4.5 * u - t * 4.6) +
                 0.3 * math.sin(9.0 * u - t * 7.2)) * (u ** 0.8)
            
            verts.append((x, y, z))

    for i in range(FLAG_NX):
        for j in range(FLAG_NY):
            a = base + i * (FLAG_NY + 1) + j
            b = base + (i + 1) * (FLAG_NY + 1) + j
            c = base + (i + 1) * (FLAG_NY + 1) + j + 1
            d = base + i * (FLAG_NY + 1) + j + 1
            tris.append((a, b, c, 1))
            tris.append((a, c, d, 1))

def build_scene(t):
    global _STATIC
    if _STATIC is None:
        _STATIC = build_castle()
    verts = list(_STATIC[0])
    tris = list(_STATIC[1])
    add_flag(verts, tris, t)
    return verts, tris

# ==========================================================================
# RENDERER
# ==========================================================================
BAYER4 = ((0, 8, 2, 10),
          (12, 4, 14, 6),
          (3, 11, 1, 9),
          (15, 7, 13, 5))

def render(verts, tris, W, H, az, elev, dist, target, F, dither=True):
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(elev), math.sin(elev)

    cam = (target[0] + dist * ce * ca,
           target[1] + dist * ce * sa,
           target[2] + dist * se)

    fwd   = norm(sub(target, cam))
    right = norm(cross(fwd, (0.0, 0.0, 1.0)))
    up    = cross(right, fwd)

    laz = az + 0.8
    L = norm((math.cos(laz) * 0.6, math.sin(laz) * 0.6, 0.8))
    Lx, Ly, Lz = L
    cx0, cy0, cz0 = cam
    fx, fy, fz = fwd
    rx, ry, rz = right
    ux, uy, uz = up

    n = len(verts)
    sxs  = [0.0] * n
    sys_ = [0.0] * n
    izs  = [0.0] * n
    vis  = [False] * n

    hw, hh = W * 0.5, H * 0.5
    for i in range(n):
        x, y, z = verts[i]
        dx = x - cx0; dy = y - cy0; dz = z - cz0
        cz = dx * fx + dy * fy + dz * fz
        if cz <= NEAR:
            continue
        inv = 1.0 / cz
        sxs[i]  = hw + F * (dx * rx + dy * ry + dz * rz) * inv
        sys_[i] = hh - F * (dx * ux + dy * uy + dz * uz) * inv * VASPECT
        izs[i]  = inv
        vis[i]  = True

    zbuf = [0.0] * (W * H)
    cbuf = [' '] * (W * H)

    for (i0, i1, i2, mode) in tris:
        if not (vis[i0] and vis[i1] and vis[i2]):
            continue

        p0 = verts[i0]; p1 = verts[i1]; p2 = verts[i2]

        ax = p1[0] - p0[0]; ay = p1[1] - p0[1]; az_ = p1[2] - p0[2]
        bx = p2[0] - p0[0]; by = p2[1] - p0[1]; bz = p2[2] - p0[2]
        nx = ay * bz - az_ * by
        ny = az_ * bx - ax * bz
        nz = ax * by - ay * bx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        if ln < 1e-12:
            continue
        nx /= ln; ny /= ln; nz /= ln

        if mode == 0:
            if nx * (cx0 - p0[0]) + ny * (cy0 - p0[1]) + nz * (cz0 - p0[2]) <= 0.0:
                continue
            d = nx * Lx + ny * Ly + nz * Lz
            if d < 0.0:
                d = 0.0
            sh = AMB + (1.0 - AMB) * d
        elif mode == 1:
            d = abs(nx * Lx + ny * Ly + nz * Lz)
            sh = 0.50 + 0.50 * d
        else:
            sh = 0.15

        v = sh * 9.0
        if v >= 9.0:
            ch_a = ch_b = RAMP[9]
            fv = 0.0
        else:
            bv = int(v)
            fv = v - bv
            ch_a = RAMP[bv]
            ch_b = RAMP[bv + 1]

        X0 = sxs[i0]; Y0 = sys_[i0]
        X1 = sxs[i1]; Y1 = sys_[i1]
        X2 = sxs[i2]; Y2 = sys_[i2]

        minx = int(min(X0, X1, X2))
        maxx = int(max(X0, X1, X2)) + 1
        miny = int(min(Y0, Y1, Y2))
        maxy = int(max(Y0, Y1, Y2)) + 1
        if minx < 0: minx = 0
        if miny < 0: miny = 0
        if maxx > W: maxx = W
        if maxy > H: maxy = H
        if minx >= maxx or miny >= maxy:
            continue

        area = (X1 - X0) * (Y2 - Y0) - (X2 - X0) * (Y1 - Y0)
        if abs(area) < 1e-9:
            continue
        iarea = 1.0 / area

        Z0 = izs[i0]; Z1 = izs[i1]; Z2 = izs[i2]

        for py in range(miny, maxy):
            fy2 = py + 0.5
            row = py * W
            brow = BAYER4[py & 3]
            for px in range(minx, maxx):
                fx2 = px + 0.5
                w0 = ((X1 - fx2) * (Y2 - fy2) - (X2 - fx2) * (Y1 - fy2)) * iarea
                if w0 < 0.0:
                    continue
                w1 = ((X2 - fx2) * (Y0 - fy2) - (X0 - fx2) * (Y2 - fy2)) * iarea
                if w1 < 0.0:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < 0.0:
                    continue
                zz = w0 * Z0 + w1 * Z1 + w2 * Z2
                k = row + px
                if zz > zbuf[k]:
                    zbuf[k] = zz
                    if dither:
                        thr = (brow[px & 3] + 0.5) * 0.0625
                    else:
                        thr = 0.5
                    cbuf[k] = ch_b if fv > thr else ch_a

    return "\n".join("".join(cbuf[y * W:(y + 1) * W]) for y in range(H))

# ==========================================================================
# MAIN LOOP
# ==========================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="3D ASCII Circular Castle.")
    ap.add_argument("--zoom",   type=float, default=1.0)
    ap.add_argument("--no-dither", action="store_true")
    return ap.parse_args()

def main():
    args = parse_args()

    os.system('')
    try:
        cols, rows = shutil.get_terminal_size((100, 42))
    except Exception:
        cols, rows = 100, 42

    # --- FIX: Clamp the size to prevent the "tiny castle" bug ---
    W = max(80, min(cols, 200))            
    H = max(35, min(rows - 1, 80))        

    # --- FIX: Calculate padding to center the canvas in the terminal ---
    h_pad = max(0, (cols - W) // 2)
    v_pad = max(0, (rows - H) // 2)
    
    # Create the padding strings
    padding_x = " " * h_pad
    padding_y = "\n" * v_pad

    # Focal length based on the clamped height
    F = H * 2.4 * args.zoom

    sys.stdout.write("\x1b[?25l")      # hide cursor
    sys.stdout.write("\x1b[2J")        # clear screen

    t0 = time.time()
    dither = not args.no_dither
    
    try:
        while True:
            frame_start = time.time()
            t = frame_start - t0
            
            # Subtle handheld camera movement
            az = AZ_BASE + math.sin(t * 0.5) * 0.025 + math.sin(t * 0.13) * 0.015
            elev = ELEV_BASE + math.cos(t * 0.4) * 0.015
            dist = DIST_BASE + math.sin(t * 0.7) * 0.15

            verts, tris = build_scene(t)
            img = render(verts, tris, W, H, az, elev, dist, TARGET, F, dither)

            # --- FIX: Apply horizontal padding to every line ---
            img_lines = img.split('\n')
            padded_img = "\n".join(padding_x + line for line in img_lines)
            
            # --- FIX: Move cursor to home, print vertical padding, then image ---
            sys.stdout.write("\x1b[H" + padding_y + padded_img)
            sys.stdout.flush()

            slack = 1.0 / 30.0 - (time.time() - frame_start)
            if slack > 0:
                time.sleep(slack)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[?25h\n")
        sys.stdout.flush()

if __name__ == "__main__":
    main()