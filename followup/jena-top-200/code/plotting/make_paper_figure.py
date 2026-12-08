"""V4 analytic clearance curves and inset with the 2 au V5 fitted edges."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

from inputs import EDGES, PRED, save
from solar_system_debris_disc import clearance as cwp

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"

# ============================================================
# PARAMETERS  (recovered 2 au belt edge + adopted stellar values)
# ============================================================
R_in = EDGES["2"]["inner"]     # recovered Kuiper Belt inner edge [au]
R_out = EDGES["2"]["outer"]   # recovered Kuiper Belt outer edge [au]
R_ab_out = 4.0     # adopted outer extent of the Main Asteroid Belt [au]
t_star = 4570.0   # stellar age [Myr]
M_star = 1.0      # stellar mass [Msun]

neptune_a = 30.07
neptune_M = 17.10 / 317.8   # Mjup
neptune_e = 0.009

M_star_1SigUp = M_star_1SigDown = 0.01
t_star_1SigUp = t_star_1SigDown = 50.0
R_in_1SigUp = EDGES["2"]["inner_up"]
R_in_1SigDown = EDGES["2"]["inner_down"]

# ============================================================
# CONSTRAINT FUNCTIONS
# ============================================================
ap = np.linspace(1, R_in, 2000)
da_over_a = R_in / ap - 1
M_sun_in_Mjup = 1047.35


def calc_Mp7(q_o_val, t_star_val, M_star_val, ap):
    """Scattering / clearing-time minimum mass [Mjup], paper Eq. (2)."""
    return 0.331 * ap * q_o_val ** (-0.25) * t_star_val ** (-0.5) * M_star_val ** 0.75


Mp7 = calc_Mp7(R_in, t_star, M_star, ap)


prescriptions = {
    "Pearce et al. (2022)": {"func": cwp.pearce_wyatt_2014_exterior, "color": "purple", "ls": "-"},
    "Wisdom (1980)":   {"func": cwp.wisdom_1980, "color": "red", "ls": "-"},
    "Duncan (1989)":   {"func": cwp.duncan_1989, "color": "orange", "ls": "-"},
    "Gladman (1993)":  {"func": cwp.gladman_1993, "color": "green", "ls": "-"},
    "Malhotra (1998)": {"func": cwp.malhotra_1998, "color": "blue", "ls": "-"},
    "Morrison (2015)": {"func": cwp.morrison_malhotra_2015_exterior, "color": "brown", "ls": "-"},
    "Lazzoni (2018)":  {"func": cwp.lazzoni_2018_exterior, "color": "cyan", "ls": "-"},
}


def invert_prescription(da_over_a, func):
    mu_values = np.zeros_like(da_over_a)
    for i, target in enumerate(da_over_a):
        if target <= 0:
            mu_values[i] = np.nan
            continue
        try:
            mu_values[i] = brentq(lambda m: func(m) - target, 1e-12, 1.0)
        except Exception:
            mu_values[i] = np.nan
    return mu_values


# ============================================================
# ERROR PROPAGATION (Pearce 2014 minimum-mass formalism)
# ============================================================
def GetGaussianAsymmetricUncertainties(up_unit, down_unit, deriv_unitPerUnit):
    up2, down2 = 0.0, 0.0
    for name in up_unit:
        d = max(min(deriv_unitPerUnit[name], 1e99), -1e99)
        if d >= 0:
            up2 += (d * up_unit[name]) ** 2
            down2 += (d * down_unit[name]) ** 2
        else:
            up2 += (d * down_unit[name]) ** 2
            down2 += (d * up_unit[name]) ** 2
    return up2 ** 0.5, down2 ** 0.5


def GetPearce2014MinimumPlanetMassErrors(
    mPlt_mJup, pltSemimajorAxis_au, pltEccentricity,
    mStar_mSun, mStar1SigUp_mSun, mStar1SigDown_mSun,
    age_myr, age1SigUp_myr, age1SigDown_myr,
    discInnerEdgeApo_au, discInnerEdgeApo1SigUp_au, discInnerEdgeApo1SigDown_au,
    isDiscAsymmetric=False,
):
    if not isDiscAsymmetric:
        pltEccentricity = 0.0
        discInnerEdgePeri1SigUp_au = discInnerEdgeApo1SigUp_au
        discInnerEdgePeri1SigDown_au = discInnerEdgeApo1SigDown_au

    up_unit = {
        "mStar_mSun": mStar1SigUp_mSun,
        "age_myr": age1SigUp_myr,
        "discInnerEdgePeri_au": discInnerEdgePeri1SigUp_au,
        "discInnerEdgeApo_au": discInnerEdgeApo1SigUp_au,
    }
    down_unit = {
        "mStar_mSun": mStar1SigDown_mSun,
        "age_myr": age1SigDown_myr,
        "discInnerEdgePeri_au": discInnerEdgePeri1SigDown_au,
        "discInnerEdgeApo_au": discInnerEdgeApo1SigDown_au,
    }

    dM, da = {}, {}
    A = (pltEccentricity / (3.0 - pltEccentricity)
         - 3.0 * discInnerEdgeApo_au
         / (discInnerEdgeApo_au * (1.0 + pltEccentricity)
            - pltSemimajorAxis_au * (1.0 + pltEccentricity) ** 2))

    dM["mStar_mSun"] = mPlt_mJup / mStar_mSun * (1.0 - 0.75 * A) / (1.0 - A)
    dM["age_myr"] = 0.5 * mPlt_mJup / age_myr * A / (1.0 - A)
    dM["discInnerEdgePeri_au"] = 0.0
    dM["discInnerEdgeApo_au"] = 9.0 / 4.0 * mPlt_mJup / (4.0 * discInnerEdgeApo_au - pltSemimajorAxis_au)

    da["mStar_mSun"] = pltSemimajorAxis_au * (dM["mStar_mSun"] / mPlt_mJup - 0.75 / mStar_mSun)
    da["age_myr"] = pltSemimajorAxis_au * (dM["age_myr"] / mPlt_mJup + 0.5 / age_myr)
    da["discInnerEdgePeri_au"] = 0.0
    da["discInnerEdgeApo_au"] = pltSemimajorAxis_au * (dM["discInnerEdgeApo_au"] / mPlt_mJup + 0.25 / discInnerEdgeApo_au)

    mUp, mDown = GetGaussianAsymmetricUncertainties(up_unit, down_unit, dM)
    aUp, aDown = GetGaussianAsymmetricUncertainties(up_unit, down_unit, da)

    return {
        "mPlt_mJup": {"value": mPlt_mJup, "1SigUp": mUp, "1SigDown": mDown},
        "pltSemimajorAxis_au": {"value": pltSemimajorAxis_au, "1SigUp": aUp, "1SigDown": aDown},
        "pltEccentricity": {"value": pltEccentricity},
    }


# ============================================================
# FIND INTERSECTIONS
# ============================================================
results = {}
for name, props in prescriptions.items():
    Mp_values = invert_prescription(da_over_a, props["func"]) * M_sun_in_Mjup * M_star
    valid = np.isfinite(Mp_values) & (Mp_values > 0)
    if np.sum(valid) > 10:
        a_valid = ap[valid]
        log_difference = np.log(Mp_values[valid]) - np.log(Mp7[valid])
        crossings = np.flatnonzero(np.diff(np.sign(log_difference)))
        if crossings.size == 0:
            continue
        crossing = crossings[-1]
        a_pred = brentq(
            lambda a: np.interp(a, a_valid, log_difference),
            a_valid[crossing],
            a_valid[crossing + 1],
        )
        M_pred = calc_Mp7(R_in, t_star, M_star, a_pred)
        results[name] = {"a": a_pred, "M": M_pred,
                         "color": props["color"], "Mp_curve": Mp_values}

pearce_res = results["Pearce et al. (2022)"]
errors = GetPearce2014MinimumPlanetMassErrors(
    mPlt_mJup=pearce_res["M"], pltSemimajorAxis_au=pearce_res["a"], pltEccentricity=0.0,
    mStar_mSun=M_star, mStar1SigUp_mSun=M_star_1SigUp, mStar1SigDown_mSun=M_star_1SigDown,
    age_myr=t_star, age1SigUp_myr=t_star_1SigUp, age1SigDown_myr=t_star_1SigDown,
    discInnerEdgeApo_au=R_in, discInnerEdgeApo1SigUp_au=R_in_1SigUp, discInnerEdgeApo1SigDown_au=R_in_1SigDown,
    isDiscAsymmetric=False,
)

# ============================================================
# PLOT
# ============================================================
fig, ax = plt.subplots(figsize=(12, 7))

ax.axvspan(0.0, R_ab_out, color="brown", alpha=0.25)
ax.axvspan(R_in, R_out, color="gray", alpha=0.35)
ax.text(R_ab_out / 2.0, 1e-1, "Asteroid Belt", ha="center", va="center",
        fontsize=18, color="darkred", fontweight="bold", rotation=90)
ax.text((R_in + R_out) / 2 - 1, 1e-1, "Kuiper Belt", ha="center", va="center",
        fontsize=18, color="dimgray", fontweight="bold", rotation=90)

for name, props in prescriptions.items():
    if name in results:
        ax.semilogy(ap, results[name]["Mp_curve"], color=props["color"], ls=props["ls"],
                    linewidth=2, label=name)

# Scattering minimum mass -- paper Eq. (2)
ax.semilogy(ap, Mp7, "k--", linewidth=2, label="Scattering (Eq. 2)")

for name, res in results.items():
    ax.plot(res["a"], res["M"], "o", color=res["color"], markersize=12,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10)

ax.errorbar(pearce_res["a"], pearce_res["M"],
            xerr=[[errors["pltSemimajorAxis_au"]["1SigDown"]], [errors["pltSemimajorAxis_au"]["1SigUp"]]],
            yerr=[[errors["mPlt_mJup"]["1SigDown"]], [errors["mPlt_mJup"]["1SigUp"]]],
            fmt="none", color="purple", capsize=5, capthick=2, elinewidth=2, zorder=9)

ax.plot(neptune_a, neptune_M, "*", color="navy", markersize=20,
        markeredgecolor="black", markeredgewidth=1, zorder=10, label="Neptune")

# Equation labels on curves -- paper numbering
ax.text(11, 90, "Eq. 1", fontsize=18, color="purple", fontweight="bold", rotation=-30)
ax.text(10, 1e-2, "Eq. 2", fontsize=18, color="black", fontweight="bold", rotation=10)

ax.set_xlim(0, 49)
ax.set_ylim(1e-4, 1e3)
ax.set_xlabel("Semi-major axis $a_p$ [AU]", fontsize=24)
ax.set_ylabel("Planet mass $M_p$ [M$_{Jup}$]", fontsize=24)
ax.set_xticks([0, 10, 20, 30, 40])
ax.tick_params(axis="both", which="major", labelsize=20)
ax.legend(loc="upper right", fontsize=14, ncol=2, framealpha=0.9, columnspacing=1.0, handlelength=1.5)
ax.grid(True, alpha=0.3)

# Inset
axins = inset_axes(ax, width="30%", height="30%", loc="upper left",
                   bbox_to_anchor=(0.12, -0.258, 1, 1), bbox_transform=ax.transAxes)
axins.axvspan(R_in, R_out, color="gray", alpha=0.35)
for name, props in prescriptions.items():
    if name in results:
        axins.semilogy(ap, results[name]["Mp_curve"], color=props["color"], ls=props["ls"], linewidth=2)
axins.semilogy(ap, Mp7, "k--", linewidth=2)
for name, res in results.items():
    axins.plot(res["a"], res["M"], "o", color=res["color"], markersize=8,
               markeredgecolor="black", markeredgewidth=1, zorder=10)
axins.errorbar(pearce_res["a"], pearce_res["M"],
               xerr=[[errors["pltSemimajorAxis_au"]["1SigDown"]], [errors["pltSemimajorAxis_au"]["1SigUp"]]],
               yerr=[[errors["mPlt_mJup"]["1SigDown"]], [errors["mPlt_mJup"]["1SigUp"]]],
               fmt="none", color="purple", capsize=4, capthick=1.5, elinewidth=1.5, zorder=9)
axins.plot(neptune_a, neptune_M, "*", color="navy", markersize=25,
           markeredgecolor="black", markeredgewidth=1, zorder=10)
axins.set_xlim(25.8, 31)
axins.set_ylim(0.03, 0.12)
axins.set_yscale("log")
axins.grid(True, alpha=0.3)
axins.tick_params(axis="both", labelsize=10)
mark_inset(ax, axins, loc1=1, loc2=4, fc="none", ec="0.5", lw=1.5)

plt.tight_layout()
expected = PRED["2"]["pearce_wyatt"]
np.testing.assert_allclose(pearce_res["a"], expected["semimajor_axis_au"], atol=.005)
np.testing.assert_allclose(pearce_res["M"]*317.8, expected["mass_mearth"], atol=.005)
save(fig,"single_planet_prediction",bbox_inches="tight")
