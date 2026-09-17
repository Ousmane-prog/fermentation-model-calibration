"""
model and calibration utilities.
This file contains only the model, data-loading helpers, simulation, cost function,
and parameter calibration routine.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import scipy.integrate as scint
from scipy import interpolate  # noqa: F401 - used by data.py via execfile(..., globals())
from scipy.optimize import minimize
from numpy import genfromtxt
from past.builtins import execfile


@dataclass
class CalibrationConfig:
    path_data: str = "./donnees"
    param_file: str = "./param_CCM_model.pickle"
    method_name: str = "Nelder-Mead"
    random_seed: int = 42
    tempref: float = 23.0
    t0: float = 0.0
    S0_init: float = 200.0
    poidsintegral: float = 1.0
    poidsfinal: float = 0.0
    bounds: tuple = ((0, 400), (0, 5), (0, 400), (0, 400), (18, 50))
    param0: tuple = (50, 0.45, 50, 150, 30)
    xatol: float = 1e-2
    maxiter: int = 5000
    maxfev: int = 5000


config = CalibrationConfig()
Infoset = None
ind0 = None

# 
path_data = config.path_data
t0 = config.t0
tempref = config.tempref
S0_init = config.S0_init
Smax = config.S0_init * 1.1
Sfin = 5
poidsintegral = config.poidsintegral
poidsfinal = config.poidsfinal

paramval = None
param_ini = None
param_ini_val = None
paramAidentif = ["transition", "coeff_hIAA", "coeff_kIAA"]
nbcoeff_transi = 1
nbcoeff_hIAA = 1
nbcoeff_kIAA = 3

no = None
ind = None
N0 = None
timing = None
Nadd = None
Temp = None
type_CO2 = None
type_pop = None
type_N = None
type_aromes = None
nbcurve = None


S0 = None
tfin = None
tf = None
tadd = None
Datatime = None
DataTemperature = None
DatatimeIAA = None
DataIAA = None
DatatimeIAA_aug = None
DataIAA_aug = None

_bootstrap_mode = False


def initialize(cfg: CalibrationConfig | None = None) -> None:
    """Load Info_dataset and fixed model parameters."""
    global config, Infoset, ind0
    global path_data, t0, tempref, S0_init, Smax, poidsintegral, poidsfinal

    if cfg is not None:
        config = cfg

    path_data = config.path_data
    t0 = config.t0
    tempref = config.tempref
    S0_init = config.S0_init
    Smax = config.S0_init * 1.1
    poidsintegral = config.poidsintegral
    poidsfinal = config.poidsfinal

    Infoset = np.loadtxt(config.path_data + "/Info_dataset.txt")
    ind0 = Infoset[:, 0].astype(int).tolist()

    _load_fixed_model_parameters()


def _load_fixed_model_parameters() -> None:
    """Load fixed CCM parameters and define the aroma parameters to identify."""
    global paramval, param_ini, param_ini_val

    with open(config.param_file, "rb") as file:
        paramval_step5 = pickle.load(file)

    paramval = {}
    paramval["B0"] = paramval_step5["B0"] * 1e9

    # hB
    paramval["coeff_hB"] = paramval_step5["coeff_hS"].copy()
    paramval["coeff_hB"][0] = paramval["coeff_hB"][0] * 1e11

    kB24 = (
        paramval_step5["coeffb_kB"]
        * (24 - paramval_step5["coeffTmin_kB"])
        * (1 - np.exp(paramval_step5["coeffc_kB"] * (24 - paramval_step5["coeffTmax_kB"])))
    ) ** 2
    if 24 < paramval_step5["coeffTmin_kB"] or 24 > paramval_step5["coeffTmax_kB"]:
        kB24 = 0

    paramval["coeff_hB"][0] = paramval["coeff_hB"][0] * kB24

    # kB
    paramval["coeffb_kB"] = paramval_step5["coeffb_kB"] / np.sqrt(kB24)
    paramval["coeffTmin_kB"] = paramval_step5["coeffTmin_kB"]
    paramval["coeffc_kB"] = paramval_step5["coeffc_kB"]
    paramval["coeffTmax_kB"] = paramval_step5["coeffTmax_kB"]

    # hNtr
    paramval["coeff_hNtr"] = paramval_step5["coeff_kS"][1]

    # MuN
    paramval["Kn"] = paramval_step5["Kn"]
    paramval["KNI"] = paramval_step5["KNI"]
    paramval["alphaN"] = paramval_step5["alphaN"]
    paramval["Kn0"] = paramval_step5["k3"] * 1e-12

    kN24 = (
        paramval_step5["coeff1_kTN"]
        + paramval_step5["coeff2_kTN"] * 24
        + paramval_step5["coeff3_kTN"] * 24**2
    )
    paramval["Kn0"] = paramval["Kn0"] * kN24

    # kN
    paramval["coeff1_kTN"] = paramval_step5["coeff1_kTN"] / kN24
    paramval["coeff2_kTN"] = paramval_step5["coeff2_kTN"] / kN24
    paramval["coeff3_kTN"] = paramval_step5["coeff3_kTN"] / kN24

    # kCO2
    kCO2func24 = paramval_step5["coeff1_kCO2"] + paramval_step5["coeff2_kCO2"] * 24
    paramval["coeff1_kCO2"] = paramval_step5["coeff1_kCO2"] / kCO2func24
    paramval["coeff2_kCO2"] = paramval_step5["coeff2_kCO2"] / kCO2func24

    # kNtr
    kNtrfunc24 = paramval_step5["coeff1_kNtr"] + paramval_step5["coeff2_kNtr"] * 24
    paramval["coeff1_kNtr"] = paramval_step5["coeff1_kNtr"] / kNtrfunc24
    paramval["coeff2_kNtr"] = paramval_step5["coeff2_kNtr"] / kNtrfunc24

    # nuS
    paramval["coeff_nuS"] = paramval_step5["coeff_nuS"].copy()
    paramval["coeff_nuS"][0] = (
        paramval["coeff_nuS"][0]
        * paramval_step5["coeff_kS"][0]
        * 1e11
        * kNtrfunc24
        * kCO2func24
    )

    # Aroma-related parameters to estimate
    paramval["transition"] = 0
    paramval["coeff_hIAA"] = 0
    paramval["eta"] = 1
    paramval["V"] = 1
    paramval["coeff_kIAA"] = [0]

    param_ini = [
        "B0", "coeff_hB", "coeffb_kB", "coeffTmin_kB", "coeffc_kB", "coeffTmax_kB",
        "coeff_hNtr", "Kn", "KNI", "alphaN", "Kn0", "coeff1_kTN", "coeff2_kTN",
        "coeff3_kTN", "coeff1_kCO2", "coeff2_kCO2", "coeff1_kNtr", "coeff2_kNtr",
        "coeff_nuS", "coeff_hIAA", "transition", "eta", "V", "coeff_kIAA", "eta",
    ]
    param_ini_val = [paramval[p] for p in param_ini]


def load_experiment_set(experiment_numbers: Sequence[int]) -> None:
    """Load the active experiment set and corresponding experimental data."""
    global no, ind, N0, timing, Nadd, Temp
    global type_CO2, type_pop, type_N, type_aromes, nbcurve

    if Infoset is None or ind0 is None:
        initialize()

    no = list(map(int, experiment_numbers))
    ind = [ind0.index(n) for n in no]

    N0 = Infoset[ind, 1] / 1000
    timing = Infoset[ind, 2]
    Nadd = Infoset[ind, 3] / 1000
    Temp = Infoset[ind, 4]
    type_CO2 = Infoset[ind, 5]
    type_pop = Infoset[ind, 6]
    type_N = Infoset[ind, 7]
    type_aromes = Infoset[ind, 8]
    nbcurve = len(ind)

    execfile("data.py", globals())
    _fix_iaa_aug(type_aromes, nbcurve)


def _fix_iaa_aug(type_aromes_arr, ncurve: int) -> None:
    """
    Rebuild DatatimeIAA_aug / DataIAA_aug with one entry per experiment.
    data.py only appends entries for type_aromes == 1; this helper restores
    indexing by experiment position.
    """
    global DatatimeIAA_aug, DataIAA_aug

    t_orig = list(DatatimeIAA_aug)
    y_orig = list(DataIAA_aug)
    DatatimeIAA_aug = [None] * ncurve
    DataIAA_aug = [None] * ncurve

    aroma_idx = 0
    for k in range(ncurve):
        if type_aromes_arr[k] == 1:
            DatatimeIAA_aug[k] = t_orig[aroma_idx]
            DataIAA_aug[k] = y_orig[aroma_idx]
            aroma_idx += 1


def FunctionSomme(S, coeff_kS, forme):
    o = 0
    if forme == "poly":
        for k in range(np.size(coeff_kS)):
            o += (S**k) * coeff_kS[k]
    if forme == "Hill":
        o = coeff_kS[0] * S**coeff_kS[2] / (coeff_kS[1]**coeff_kS[2] + S**coeff_kS[2])
    if forme == "Michaelis-menten":
        o = S / (coeff_kS[0] + S)
    if forme == "anti Michaelis-menten":
        o = coeff_kS[0] / (coeff_kS[0] + S)
    if forme == "bosse":
        z = (S - coeff_kS[1]) / coeff_kS[2]
        o = coeff_kS[0] / (1 + z**2)
    if forme == "exp":
        o = coeff_kS[0] * np.exp(-coeff_kS[1] * S)
    if forme == "saturation":
        o = coeff_kS[0] ** coeff_kS[1] / (coeff_kS[0] ** coeff_kS[1] + S ** coeff_kS[1])
    if forme == "anti-Hill":
        o = coeff_kS[0] * coeff_kS[1] ** coeff_kS[2] / (coeff_kS[1] ** coeff_kS[2] + S ** coeff_kS[2])
    if forme == "bosse exp":
        o = coeff_kS[0] * S * np.exp(-S / coeff_kS[1])
    if forme == "Hill3":
        o = coeff_kS[0] * S**3 / (0.2**3 + S**3)
    return o


def FunctionTemp(T, tempref, coeff_kT, forme):
    o = 0
    if forme == "poly":
        o += 1
        for k in range(np.size(coeff_kT)):
            o += ((T - tempref) ** (k + 1)) * coeff_kT[k]
    if forme == "bosse exp":
        o = T / tempref * np.exp(-(T - tempref) * coeff_kT[0])
    if forme == "Arrhenius":
        o = np.exp(-coeff_kT[0] * ((1 / T) - (1 / tempref)))
    if forme == "Sharpe-Schoolfield":
        s = 1 + np.exp(-coeff_kT[1] * (1 / tempref - 1 / coeff_kT[2]))
        o = (
            s
            * np.exp(-coeff_kT[0] * (1 / T - 1 / tempref))
            / (1 + np.exp(-coeff_kT[1] * (1 / T - 1 / coeff_kT[2])))
        )
    return o


def fermenter(x, t, S0_value, paramval1, tf_value, tadd_value, Naj, Tempval, Datat, Datay):
    N, B, Ntr, CO2, D, Enz, IAA = x

    if Tempval == 0:
        Tval = np.interp(t, Datat, Datay)
    else:
        Tval = Tempval

    S = max(S0_value - 2.17 * CO2, 0)
    if D < 0:
        D = 0

    kB = (
        paramval1["coeffb_kB"]
        * (Tval - paramval1["coeffTmin_kB"])
        * (1 - np.exp(paramval1["coeffc_kB"] * (Tval - paramval1["coeffTmax_kB"])))
    ) ** 2
    kTN = paramval1["coeff1_kTN"] + paramval1["coeff2_kTN"] * Tval + paramval1["coeff3_kTN"] * Tval**2
    kNtr = paramval1["coeff1_kNtr"] + paramval1["coeff2_kNtr"] * Tval
    kCO2 = paramval1["coeff1_kCO2"] + paramval1["coeff2_kCO2"] * Tval

    coeffhB = paramval1["coeff_hB"]
    hB = coeffhB[0] * S / (coeffhB[1] + S)
    hNtr = np.exp(-paramval1["coeff_hNtr"] * S)

    coeffnus = paramval1["coeff_nuS"]
    nuS = coeffnus[0] * S / (S + coeffnus[1] + coeffnus[2] * S * (CO2 ** coeffnus[3]))

    MuN = (paramval1["Kn0"] * N) / (
        N + paramval1["Kn"] + paramval1["KNI"] * N * abs(CO2) ** paramval1["alphaN"]
    )

    kIAA = FunctionTemp(Tval, config.tempref, paramval1["coeff_kIAA"], "Sharpe-Schoolfield")
    transi = FunctionSomme(S, paramval1["transition"], "anti Michaelis-menten")
    MM = Enz * FunctionSomme(D, paramval1["coeff_hIAA"], "Hill3")

    dx = np.zeros(7)
    dx[0] = -kTN * B * MuN
    dx[1] = -dx[0] * hB * kB
    dx[2] = -dx[0] * hNtr * kNtr
    dx[3] = kCO2 * nuS * Ntr
    dx[4] = transi * dx[3] - MM * kIAA - D
    dx[5] = (-dx[0]) * transi
    dx[6] = MM * kIAA
    return dx


def build_parameter_dict(param_opt: Sequence[float]) -> dict:
    """Insert optimized aroma parameters into the fixed parameter dictionary."""
    paramval1 = {param_ini[k]: param_ini_val[k] for k in range(len(param_ini))}

    nn = 0
    for pname in paramAidentif:
        if pname == "transition":
            paramval1[pname] = np.hstack([param_opt[nn: nn + nbcoeff_transi]])
            nn += nbcoeff_transi
        elif pname == "coeff_hIAA":
            paramval1[pname] = np.hstack([param_opt[nn: nn + nbcoeff_hIAA]])
            nn += nbcoeff_hIAA
        elif pname == "coeff_kIAA":
            paramval1[pname] = np.hstack([param_opt[nn: nn + nbcoeff_kIAA]])
            nn += nbcoeff_kIAA
    return paramval1


def simulate(param_opt: Sequence[float]):
    """Simulate the model for the currently active experiment set."""
    paramval1 = build_parameter_dict(param_opt)

    simut = []
    simuy = []

    for k in np.arange(len(ind)):
        sucre0 = S0[k]
        x0 = np.array([N0[k], 1e9, 0, 0, 0, 0, 0])

        if tadd[k] < tf[k] and tadd[k] > 0:
            t1 = np.arange(config.t0, tadd[k], 0.01)
            y1 = scint.odeint(
                fermenter, x0, t1,
                args=(sucre0, paramval1, tf[k], tadd[k], Nadd[k], Temp[k], Datatime[k], DataTemperature[k]),
            )
            x0 = np.copy(y1[-1, :])
            x0[0] += Nadd[k]

            t2 = np.arange(tadd[k], tf[k] + 105, 0.01)
            y2 = scint.odeint(
                fermenter, x0, t2,
                args=(sucre0, paramval1, tf[k], tadd[k], Nadd[k], Temp[k], Datatime[k], DataTemperature[k]),
            )
            t = np.hstack([t1, t2])
            y = np.vstack([y1, y2])
        else:
            t = np.arange(config.t0, tf[k] + 105, 0.01)
            y = scint.odeint(
                fermenter, x0, t,
                args=(sucre0, paramval1, tf[k], tadd[k], Nadd[k], Temp[k], Datatime[k], DataTemperature[k]),
            )

        simut.append(t)
        simuy.append(y)

    return simut, simuy, paramval1


def point_error(i, y, t, data_t, data):
    f = np.interp(data_t[i], t, y)
    return (data[i] - f) ** 2

# error function for the calibration of the model
def trajectory_error(y, t, tf_value, data_t, data):
    Somme = 0
    Somme_den = 0
    for i in range(len(data) - 1):
        if data_t[i + 1] <= tf_value:
            delta = data_t[i + 1] - data_t[i]
            Somme += delta * 0.5 * (
                point_error(i + 1, y, t, data_t, data) + point_error(i, y, t, data_t, data)
            )
            Somme_den += delta * 0.5 * (data[i + 1] ** 2 + data[i] ** 2)
    if tf_value == 0 or Somme_den == 0:
        return 0
    return (Somme / Somme_den) * (1 / tf_value)


def cost_function(param: Sequence[float]) -> float:
    simut, simuy, _ = simulate(param)
    c = 0
    for k in np.arange(nbcurve):
        if type_aromes[k] == 1:
            tt = simut[k]
            vv = simuy[k][:, -1]
            c += trajectory_error(vv, tt, tf[k], DatatimeIAA[k], DataIAA[k]) * config.poidsintegral
            c += point_error(-1, vv, tt, DatatimeIAA_aug[k], DataIAA_aug[k]) * config.poidsfinal
    return float(c)


def calibrate(
    experiment_numbers: Sequence[int],
    param0: Sequence[float] | None = None,
    bootstrap_mode: bool = False,
):
    """Load a set of experiments and optimize the aroma parameters."""
    global _bootstrap_mode
    _bootstrap_mode = bootstrap_mode

    if param0 is None:
        param0 = config.param0

    load_experiment_set(experiment_numbers)
    result = minimize(
        cost_function,
        param0,
        bounds=config.bounds,
        method=config.method_name,
        options={"xatol": config.xatol, "maxiter": config.maxiter, "maxfev": config.maxfev},
    )
    return result


def get_active_aroma_indices() -> list[int]:
    return [k for k in range(len(ind)) if type_aromes[k] == 1]


def parameter_vector_from_row(row) -> np.ndarray:
    return np.array([
        row["p1_transition"],
        row["p2_hIAA"],
        row["p3_kIAA_1"],
        row["p4_kIAA_2"],
        row["p5_kIAA_3"],
    ])
