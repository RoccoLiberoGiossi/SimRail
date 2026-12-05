from simrail.lib.contact_settings import *
from simrail.lib.normLib.contact_methods import (
    eqv_el_normal_contact,
    kik_pio_normal_contact,
)
from simrail.lib.contact_material import material, kalker_coefficients
from simrail.lib.dynLib.contact_dyn_state import dynamic_state
from simrail.lib.jittable_functions import compute_fastsim_core


class tangent_creepage:
    def __init__(self, nu_x=0.0, nu_y=0.0, phi=0.0):
        self.nu_x = nu_x
        self.nu_y = nu_y
        self.phi = phi

class fastsim:
    def __init__(self, discratization=58, bound = "pressure", spin_weight = "L_phi"):
            """
            discratization = the patch discratization in x and y (default 58)

            bound = the normal pressure bound type: "pressure" or "parabolic" (default "pressure")

            spin_weight = weight of the spin flexibility: "L_phi" or "L_1" (default "L_phi")
            """
            self.discratization = discratization
            self.bound = bound # pressure, parabolic
            self.spin_weight = spin_weight # L_1, L_phi
            self.reset_to_zero()
    
    def reset_to_zero(self):
        n = self.discratization
        self.F_x = 0.0
        self.F_y = 0.0
        self.xx = np.zeros(1)
        self.yy = np.zeros(1)
        for name in ("p_x", "p_y", "s_x", "s_y", "s_out", "g_bound"):
            setattr(self, name, np.zeros((n, n)))

    def calc_tangent_force(
        self, contact_patch, material_properties, kalker_tables, slip_state, state_dyn
    ):

        if isinstance(contact_patch, eqv_el_normal_contact):
            if not isinstance(self, fastsim):
                raise TypeError(
                    "Error in FASTSIM calculation: not a fastsim method provided"
                )
            if not isinstance(material_properties, material):
                raise TypeError("Error in FASTSIM calculation: not a material method")
            if not isinstance(state_dyn, dynamic_state):
                raise TypeError(
                    "Error in FASTSIM calculation: not a correct dynamic state method"
                )
            if not isinstance(slip_state, tangent_creepage):
                raise TypeError(
                    "Error in FASTSIM calculation: not a correct dynamic state method"
                )
            if not isinstance(kalker_tables, kalker_coefficients):
                raise TypeError(
                    "Error in FASTSIM calculation: not a correct dynamic state method"
                )
            a = contact_patch.semi_axis_a
            b = contact_patch.semi_axis_b
            # Interpolating values
            c_11 = kalker_tables.pchip_interp_c_11(a / b)
            c_22 = kalker_tables.pchip_interp_c_22(a / b)
            c_23 = kalker_tables.pchip_interp_c_23(a / b)
            # Calculating L_x, L_y, and L_phi
            L_x = 8 * a / (3 * material_properties.G * c_11)
            L_y = 8 * a / (3 * material_properties.G * c_22)
            L_phi = np.pi * a**2 / (4 * material_properties.G * np.sqrt(a * b) * c_23)
            # Calculating r and q
            r = 2 * b / (self.discratization - 1)  # d_b
            yy = np.linspace(-b, b, self.discratization)
            q = 2 * a / (self.discratization - 1)  # d_a
            xx = np.linspace(-a, a, self.discratization)
            # Call JIT-compiled core
            results = compute_fastsim_core(
                xx, yy, q, r, a, b,
                contact_patch.normal_force,
                material_properties.friction,
                L_x, L_y, L_phi,
                slip_state.nu_x,
                slip_state.nu_y,
                slip_state.phi,
                state_dyn.state_v_x,
                self.discratization,
                self.bound,
            )

            # Unpack results
            (
                self.p_x, self.p_y,
                self.s_x, self.s_y,
                self.s_out, self.g_bound,
                self.F_x, self.F_y,
            ) = results

            self.xx = xx
            self.yy = yy

        elif isinstance(contact_patch, kik_pio_normal_contact):
            if not isinstance(self, fastsim):
                raise TypeError(
                    "Error in FASTSIM calculation: not a fastsim method provided"
                )
            if not isinstance(material_properties, material):
                raise TypeError("Error in FASTSIM calculation: not a material method")
            if not isinstance(state_dyn, dynamic_state):
                raise TypeError(
                    "Error in FASTSIM calculation: not a correct dynamic state method"
                )
            if not isinstance(slip_state, tangent_creepage):
                raise TypeError(
                    "Error in FASTSIM calculation: not a correct dynamic state method"
                )
            if not isinstance(kalker_tables, kalker_coefficients):
                raise TypeError(
                    "Error in FASTSIM calculation: not a correct dynamic state method"
                )

            pz = np.asarray(contact_patch.pressure_patch, float)
            x = np.asarray(contact_patch.x_patch, float)
            y = np.asarray(contact_patch.y_patch, float)
            xl = np.asarray(contact_patch.xl_patch, float)

            kalker = lambda ab: (
                float(kalker_tables.pchip_interp_c_11(ab)),
                float(kalker_tables.pchip_interp_c_22(ab)),
                float(kalker_tables.pchip_interp_c_23(ab)),
            )

            results = self.fastsim_grid(
                pz, x, y,
                slip_state.nu_x,
                slip_state.nu_y,
                slip_state.phi,
                material_properties.friction,
                material_properties.G,
                kalker, xl,
                self.discratization,
                bound=self.bound,
                spin_flex=self.spin_weight
            )

            self.p_x, self.p_y, self.s_x, self.s_y, self.F_x, self.F_y, _ = results

            self.xx, self.yy = x, y
            self.s_out = np.hypot(self.s_x, self.s_y)
            self.g_bound = material_properties.friction * pz.T

        else:
            raise TypeError(
                "Error in FASTSIM calculation: not an equivalent ellipse normal contact method"
            )

    def split_zones(self, xl):
        """Indices of separate zones: runs of consecutive rows with xl > 0."""
        on = xl > 0
        edges = np.flatnonzero(np.diff(np.r_[False, on, False].astype(int)))
        return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]

    def zone_properties(self, y, xl_z, G, kalker):
        """Equivalent ellipse + elasticity parameters of ONE zone (rows y, half-lengths xl_z)."""
        dy = y[1] - y[0]
        A = 2 * xl_z.sum() * dy
        l = 2 * xl_z.max()
        W = len(xl_z) * dy
        lam = l / W
        b_e = np.sqrt(A / (np.pi * lam))
        a_e = lam * b_e  # a_e/b_e = lam, pi a_e b_e = A
        C = (
            kalker(a_e / b_e) if callable(kalker) else kalker
        )  # (c11,c22,c23) of the equivalent ellipse
        I2 = (xl_z**2).sum() * dy
        I3 = (xl_z**3).sum() * dy
        L = (
            2 * np.pi * I2 / (G * A * C[0]),
            2 * np.pi * I2 / (G * A * C[1]),
            2 * I3 / (3 * G * (A / np.pi) ** 1.5 * C[2]),
        )
        return dict(A=A, l=l, W=W, lam=lam, a_e=a_e, b_e=b_e, C=C, L=L)

    def fastsim_grid(
        self,
        pz, x, y,
        vx, vy, phi,
        mu, G, kalker,
        xl, discratization,
        bound="pressure", # parabolic
        spin_flex="Lphi",
    ):
        """pz[j,i]: normal pressure at (y[j], x[i]) (uniform grids). creep=(vx, vy, phi).
        kalker: callable(a/b) -> (c11,c22,c23) for the equivalent ellipse of each zone (e.g. your elliptic lookup),
                or a fixed tuple. xl: optional exact half-length of each row (else estimated from pz>0).
        Returns px, py, sx, sy, Fx, Fy, zones.
        px, py : traction fields [Pa];  sx, sy : slip velocity fields, non-dimensional (divide by V -> multiply by V for m/s);
        s = w - (elastic part), exactly 0 in the stick zone; |s|>0 marks the slip zone.
        zones  : list of dicts (equivalent ellipse, coefficients, flexibilities, zone forces).
        """
        dx = abs(x[1] - x[0])
        dy = abs(y[1] - y[0])
        ny = discratization
        nx = discratization

        L1 = np.ones(ny)
        L2 = np.ones(ny)
        L3 = np.ones(ny)  # dummy values outside any zone (no pressure there)

        zones = []

        for r0, r1 in self.split_zones(xl):
            zp = self.zone_properties(y[r0:r1], xl[r0:r1], G, kalker)
            zp["rows"] = (r0, r1)
            zones.append(zp)
            L1[r0:r1], L2[r0:r1], L3[r0:r1] = zp["L"]

        gmat = mu * pz
        if bound == "parabolic":
            gmat = np.zeros_like(pz)
            for zp in zones:
                r0, r1 = zp["rows"]
                Pz = np.where(
                    pz[r0:r1] > 0, xl[r0:r1, None] ** 2 - x[None, :] ** 2, 0.0
                )
                Nz = pz[r0:r1].sum() * dx * dy
                gmat[r0:r1] = mu * Nz * Pz / (Pz.sum() * dx * dy)
        Lsx = L3 if spin_flex == "Lphi" else L1

        px = np.zeros_like(pz)
        py = np.zeros_like(pz)
        sx = np.zeros_like(pz)
        sy = np.zeros_like(pz)
        pxp = np.zeros(ny)
        pyp = np.zeros(ny)

        for i in range(nx - 1, -1, -1):  # leading edge -> trailing edge
            wx = vx - phi * y * L1 / Lsx  # rigid slip, x   (Eq.19 for spin_flex='L1')
            wy = (vy + phi * x[i] * L2 / L3)  # rigid slip, y   (spin term expressed with L2: L_z -> L_y)
            tx = pxp - dx * (vx / L1 - phi * y / Lsx)  # trial traction (stick)
            ty = pyp - dx * (vy / L2 + phi * x[i] / L3)  # = pyp - dx*wy/L2
            g = gmat[:, i]
            mag = np.hypot(tx, ty)
            inside = pz[:, i] > 0  # cells carrying pressure
            clip = (mag > g) & inside  # slip cells (only where there is contact)
            k = np.where(
                mag > g, g / np.maximum(mag, 1e-300), 1.0
            )  # traction bound (also zeroes traction outside the patch)
            nx_, ny_ = tx * k, ty * k
            # slip velocity = rigid slip minus the elastic part taken up by the foundation: s = w + L*(p_new - p_old)/dx
            sx[:, i] = np.where(clip, wx + L1 * (nx_ - pxp) / dx, 0.0)
            sy[:, i] = np.where(clip, wy + L2 * (ny_ - pyp) / dx, 0.0)
            pxp, pyp = nx_, ny_
            px[:, i] = pxp
            py[:, i] = pyp
        for zp in zones:
            r0, r1 = zp["rows"]
            zp["Fx"] = px[r0:r1].sum() * dx * dy
            zp["Fy"] = py[r0:r1].sum() * dx * dy

        return px.T, py.T, sx.T, sy.T, px.sum() * dx * dy, py.sum() * dx * dy, zones

# ----------------------------------------------------------------------------------------------- #
# FaStrip (Sichani, Enblom, Berg, Veh. Syst. Dyn. 54(6), 2016) for equivalent (elliptic) and       #
# Kik-Piotrowski (non-elliptic) patches. Append to tangent_methods.py (needs the same imports as   #
# fastsim: np, eqv_el_normal_contact, kik_pio_normal_contact, material, kalker_coefficients,       #
# dynamic_state and the tangent_creepage class defined there).                                     #
# Output layout is the SAME as fastsim:  fields are [x, y] ; xx, yy are the grid vectors.          #
# ----------------------------------------------------------------------------------------------- #
class fastrip:
    """Equation numbers refer to the FaStrip paper. Traction law: elliptic bound mu*p(x,y) (strip theory) in the
    slip zone, stick zone from strip theory, stress direction from a modified FASTSIM (parabolic bound).
    Slip velocities: paper Eqs.(24),(25),(28),(29) in the slip zone, exactly 0 in the stick zone.
      s_x, s_y   [m/s]  = V * relative slip, V = state_dyn.state_v_x   (same units as fastsim)
      s_out      [m]    = |relative slip| * dx  (sliding distance per cell passage, same definition as fastsim)
      s_x_rel, s_y_rel  dimensionless relative slip velocity (s/V), as plotted in the paper's Fig. 16."""

    def __init__(self, discratization=58):
        self.discratization = discratization
        self.reset_to_zero()

    def reset_to_zero(self):
        n = self.discratization
        self.F_x = 0.0
        self.F_y = 0.0
        self.xx = np.zeros(1)
        self.yy = np.zeros(1)
        for name in ("p_x", "p_y", "s_x", "s_y", "s_out", "s_x_rel", "s_y_rel", "g_bound"):
            setattr(self, name, np.zeros((n, n)))
        self.stick = np.zeros((n, n), bool)
        self.slip = np.zeros((n, n), bool)
        self.zones = []

    # ------------------------------------------------------------------ interface (same as fastsim)
    def calc_tangent_force(
        self, contact_patch, material_properties, kalker_tables, slip_state, state_dyn
    ):
        if not isinstance(contact_patch, (eqv_el_normal_contact, kik_pio_normal_contact)):
            raise TypeError("Error in FASTRIP calculation: not a valid normal contact method")
        if not isinstance(material_properties, material):
            raise TypeError("Error in FASTRIP calculation: not a material method")
        if not isinstance(state_dyn, dynamic_state):
            raise TypeError("Error in FASTRIP calculation: not a correct dynamic state method")
        if not isinstance(slip_state, tangent_creepage):
            raise TypeError("Error in FASTRIP calculation: not a correct creepage method")
        if not isinstance(kalker_tables, kalker_coefficients):
            raise TypeError("Error in FASTRIP calculation: not a correct kalker tables method")

        N = float(np.squeeze(contact_patch.normal_force))
        if N <= 0.0:                       # unused patch slot (reset_to_zero sets its attributes to 0)
            self.reset_to_zero()
            return

        mu = float(material_properties.friction)
        G = float(material_properties.G)
        nu = material_properties.Shear_Modulus
        kalker = self._kalker(kalker_tables)
        n = self.discratization

        if isinstance(contact_patch, eqv_el_normal_contact):
            a = float(np.squeeze(contact_patch.semi_axis_a))
            b = float(np.squeeze(contact_patch.semi_axis_b))
            if a <= 0.0 or b <= 0.0:
                self.reset_to_zero()
                return
            y = -b + (np.arange(n) + 0.5) * (2 * b / n)          # cell-centred grids
            x = -a + (np.arange(n) + 0.5) * (2 * a / n)
            xl = a * np.sqrt(1.0 - (y / b) ** 2)
            pre_p = 3 * N / (2 * np.pi * a * b) / a              # p0/a0 of the Hertz ellipsoid
            C = kalker(a / b)
            L = (
                8 * a / (3 * G * C[0]),
                8 * a / (3 * G * C[1]),
                np.pi * a**2 / (4 * G * np.sqrt(a * b) * C[2]),
            )
            zones = [dict(rows=(0, n), A=np.pi * a * b, l=2 * a, W=2 * b, lam=a / b,
                          a_e=a, b_e=b, C=C, L=L)]
        else:  # kik_pio_normal_contact (one sub-patch = one zone)
            pz_patch = np.asarray(contact_patch.pressure_patch, float)
            x = np.asarray(contact_patch.x_patch, float)
            y = np.asarray(contact_patch.y_patch, float)
            xl = np.asarray(contact_patch.xl_patch, float)
            pre_p = float(np.squeeze(contact_patch.pressure_0)) / np.interp(0.0, y, xl)   # pressure_0 / xl_0
            zones = []
            for r0, r1 in self.split_zones(xl):
                zp = self.zone_properties(y[r0:r1], xl[r0:r1], G, kalker)
                zp["rows"] = (r0, r1)
                zones.append(zp)

        qx, qy, stick, inside, pz, Fx, Fy, sxr, syr = self._fastrip_core(
            x, y, xl, pre_p, zones, mu, G, nu,
            slip_state.nu_x, slip_state.nu_y, slip_state.phi,
        )

        # outputs in the fastsim layout [x, y]
        self.p_x, self.p_y = qx.T, qy.T
        self.stick, self.slip = stick.T, (inside & ~stick).T
        self.g_bound = mu * pz.T
        V = float(state_dyn.state_v_x)
        self.s_x_rel, self.s_y_rel = sxr.T, syr.T                      # dimensionless (s/V)
        self.s_x, self.s_y = V * sxr.T, V * syr.T                      # m/s
        self.s_out = np.hypot(sxr, syr).T * abs(x[1] - x[0])           # m (sliding distance per cell passage)
        self.F_x, self.F_y = Fx, Fy
        self.xx, self.yy = x, y
        self.zones = zones

    @staticmethod
    def _kalker(kalker_tables):
        ab_min, ab_max = kalker_tables.pchip_interp_c_11.x[[0, -1]]

        def kalker(ab):
            ab = float(np.clip(ab, ab_min, ab_max))      # PCHIP extrapolates badly outside the table
            return (
                float(kalker_tables.pchip_interp_c_11(ab)),
                float(kalker_tables.pchip_interp_c_22(ab)),
                float(kalker_tables.pchip_interp_c_23(ab)),
            )

        return kalker

    def split_zones(self, xl):
        """Indices of separate zones: runs of consecutive rows with xl > 0."""
        on = xl > 0
        edges = np.flatnonzero(np.diff(np.r_[False, on, False].astype(int)))
        return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]

    def zone_properties(self, y, xl_z, G, kalker):
        """Piotrowski-Kik equivalent ellipse + elasticity parameters of ONE zone."""
        dy = y[1] - y[0]
        A = 2 * xl_z.sum() * dy
        l = 2 * xl_z.max()
        W = len(xl_z) * dy
        lam = l / W
        b_e = np.sqrt(A / (np.pi * lam))
        a_e = lam * b_e                       # a_e/b_e = lam, pi a_e b_e = A
        C = kalker(a_e / b_e) if callable(kalker) else kalker
        I2 = (xl_z**2).sum() * dy
        I3 = (xl_z**3).sum() * dy
        L = (
            2 * np.pi * I2 / (G * A * C[0]),
            2 * np.pi * I2 / (G * A * C[1]),
            2 * I3 / (3 * G * (A / np.pi) ** 1.5 * C[2]),
        )
        return dict(A=A, l=l, W=W, lam=lam, a_e=a_e, b_e=b_e, C=C, L=L)

    # ------------------------------------------------------------------ FaStrip core (arrays are [y, x] here)
    def _fastrip_core(self, x, y, xl, pre_p, zones, mu, G, nu, vx, vy, phi):
        ny, nx = len(y), len(x)
        dx, dy = abs(x[1] - x[0]), abs(y[1] - y[0])
        X = x[None, :]
        A = xl[:, None]
        inside = np.abs(X) < A
        pz = np.where(inside, pre_p * np.sqrt(np.maximum(A**2 - X**2, 0.0)), 0.0)
        P = np.where(inside, A**2 - X**2, 0.0)

        # per-zone parameters expanded to rows
        a0, b0, c11, c22, c23, Lx, Ly, Lp, Nf = (np.ones(ny) for _ in range(9))
        gf = np.zeros((ny, nx))
        for zp in zones:
            r0, r1 = zp["rows"]
            Nz = pz[r0:r1].sum() * dx * dy
            ae, be = zp["a_e"], zp["b_e"]
            a0[r0:r1], b0[r0:r1] = ae, be
            c11[r0:r1], c22[r0:r1], c23[r0:r1] = zp["C"]
            Lx[r0:r1], Ly[r0:r1], Lp[r0:r1] = zp["L"]
            Nfz = (1 + (1 - ae / be) ** 4) * Nz if ae / be < 1 else Nz            # Eq.(16)
            gf[r0:r1] = mu * Nfz * P[r0:r1] / (P[r0:r1].sum() * dx * dy)           # parabolic bound, Eq.(19)

        p0 = pre_p * a0
        xi = -G / (2 * mu * p0) * vx                                               # Eqs.(8)-(10)
        eta = -G / (2 * mu * p0) * (1 - nu) * vy
        psi = -G / (2 * mu * p0) * a0 * phi
        cxr = 4 * (1 - nu) / np.pi**2 * c11                                        # Eqs.(11)-(13)
        cyr = 4 / np.pi**2 * c22
        xi = cxr * xi
        eta = cyr * eta
        psi = 3 / np.pi * np.sqrt(b0 / a0) * c23 * psi

        def direction(Lx_, Ly_, Lp_):                                              # Eqs.(17)-(21)
            rx = np.zeros((ny, nx))
            ry = np.zeros((ny, nx))
            sat = np.ones((ny, nx), bool)
            qx = np.zeros(ny)
            qy = np.zeros(ny)
            for i in range(nx - 1, -1, -1):
                tx = qx - (vx / Lx_ - phi * y / Lp_) * dx
                ty = qy - (vy / Ly_ + phi * x[i] / Lp_) * dx
                mag = np.hypot(tx, ty)
                g = gf[:, i]
                clip = mag > g
                s = np.where(clip, g / np.maximum(mag, 1e-300), 1.0)
                qx, qy = tx * s, ty * s
                m = np.maximum(np.hypot(qx, qy), 1e-300)
                rx[:, i], ry[:, i] = qx / m, qy / m
                sat[:, i] = clip | ~inside[:, i]
            return rx, ry, sat.all(axis=1)

        rx, ry, full = direction(Lx, Ly, Lp)
        den = np.sqrt(vx**2 + vy**2 + a0 * b0 * phi**2)
        if full.any() and np.any(den[full] > 0):                                   # Eq.(15)
            LT = (abs(vx) * Lx + abs(vy) * Ly + np.sqrt(a0 * b0) * abs(phi) * Lp) / np.maximum(den, 1e-300)
            rx2, ry2, _ = direction(LT, LT, LT)
            rx[full], ry[full] = rx2[full], ry2[full]

        # strip theory, Eqs.(1)-(7), (22)-(23)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = (np.sqrt(eta**2 + (1 - psi**2) * (xi - psi * y / a0) ** 2) + eta * psi) / (1 - psi**2) * a0 / (1 - nu)   # Eq.(4)
        valid = np.isfinite(d) & (psi**2 < 1) & (d >= 0) & (d < xl) & (xl > 0)
        d = np.where(valid, d, xl)
        u = xi - psi * y / a0
        w = eta + psi * d / a0
        nrm = np.maximum(np.sqrt(u**2 + w**2), 1e-300)
        kap, lam = u / nrm, w / nrm                                                # Eqs.(5),(6)
        lamp = lam - psi                                                           # Eq.(7)
        D = d[:, None]
        s1 = np.sqrt(np.maximum(A**2 - X**2, 0.0))
        s2 = np.sqrt(np.maximum((A - D) ** 2 - (X - D) ** 2, 0.0))
        stick = valid[:, None] & (X > -A + 2 * D) & inside
        pre = mu * pre_p
        qx = np.where(stick, pre * kap[:, None] * (s1 - s2), pre * rx * s1)
        qy = np.where(stick, pre * (lam[:, None] * s1 - lamp[:, None] * s2), pre * ry * s1)
        qx, qy = np.where(inside, qx, 0.0), np.where(inside, qy, 0.0)

        # relative slip velocity s/V, Eqs.(24),(25),(28),(29): only in the slip zone (0 in stick). mu*p0/(G*a0) = mu*pre_p/G.
        # For fully slipping strips d = xl, so (x-d)+sqrt((x-d)^2-(a-d)^2) = 0 and the kappa'/lambda' terms drop out, as required.
        T = X - D
        root = np.sqrt(np.maximum(T**2 - (A - D) ** 2, 0.0))
        fac = mu * pre_p / G
        sxr = vx - phi * y[:, None] + cxr[:, None] * fac * (rx * X - kap[:, None] * (T + root))     # Eq.(28)
        syr = vy + phi * X + cyr[:, None] * fac * (ry * X - lamp[:, None] * (T + root))             # Eq.(29)
        slipmask = inside & ~stick
        sxr, syr = np.where(slipmask, sxr, 0.0), np.where(slipmask, syr, 0.0)
        for zp in zones:
            r0, r1 = zp["rows"]
            zp["Fx"], zp["Fy"] = qx[r0:r1].sum() * dx * dy, qy[r0:r1].sum() * dx * dy
        return qx, qy, stick, inside, pz, qx.sum() * dx * dy, qy.sum() * dx * dy, sxr, syr
