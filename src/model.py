"""Modèles de recherche opérationnelle du copilote.

1. Risque de glace par Monte Carlo (croyance du bord vs vérité terrain).
2. Optimisation robuste route + vitesse (CP-SAT, contrainte probabiliste par scénarios).
3. Front de Pareto, contrefactuel minimal, attribution de Shapley, rejeu de la collision.
"""
from __future__ import annotations
import itertools, math
import numpy as np
from scipy.special import ndtr
from ortools.sat.python import cp_model

from .geo import dist_point_segment_nm, segment_points

SPEEDS = np.array([12, 14, 16, 18, 19, 20, 21, 22, 22.5, 23], float)
HIST_SPEED = 22.5
K_FUEL = None                    # tonnes / h / nœud^3, calibré dans calibrate()
T_REACT_S = 55.0                 # temps de réaction + giration (hyp.)
SIGMA = 0.45                     # dispersion log-normale de la distance de détection
W_CORR = 0.06                    # largeur de couloir « sur la route » (nm)
VIS_NIGHT, VIS_DAY = 0.30, 1.2   # distance médiane de détection visuelle (nm), nuit noire calme / jour clair
RADAR_MED, RADAR_REL = 1.5, 0.90
COS42 = math.cos(math.radians(42))
BG_C, BG_SD = (46.0, -50.0), (3.0, 5.0)   # glace diffuse des Grands Bancs
TRUTH = dict(clat=(41.9, 0.2), clon=(-49.8, 0.4), ncore=60.0, nbg=1500.0)
PRIOR = dict(clat=43.0, clon=-49.0, sdlat=1.6, sdlon=2.5)
TECHS = ("radar", "ice_forecast", "speed_rule", "radio_priority")


def calibrate(ship):
    global K_FUEL
    K_FUEL = ship["coal_t_per_day_service"] / 24.0 / ship["service_speed_kn"] ** 3
    return K_FUEL


# ------------------------------------------------------------------ champ de glace (Monte Carlo)
def _lognorm(rng, mean, sig, S):
    return mean * np.exp(rng.normal(-sig ** 2 / 2, sig, S))


def sample_truth(S, rng):
    return dict(clat=rng.normal(*TRUTH["clat"], S), clon=rng.normal(*TRUTH["clon"], S),
                slat=rng.uniform(.35, .65, S), slon=rng.uniform(.8, 1.5, S),
                ncore=_lognorm(rng, TRUTH["ncore"], .3, S), nbg=_lognorm(rng, TRUTH["nbg"], .3, S))


def known_warnings(warnings, t_h, techs, world_delivery=True):
    """Avertissements connus du pont à l'heure t_h (heures depuis minuit le 14 avril)."""
    out = []
    for w in warnings:
        if "radio_priority" in techs:
            if w["t_recv_h"] <= t_h: out.append(w)
        elif w["delivered_1912"] and w["t_captain_h"] <= t_h:
            out.append(w)
    return out


def sample_belief(S, rng, known, techs):
    """Croyance du bord sur le champ de glace : ne triche pas (pas de position exacte de l'iceberg)."""
    if "ice_forecast" in techs:
        # compétence de la prévision : centre connu à ~0,2° près, incertitude résiduelle réduite
        clat, clon, sdl, sdo = TRUTH["clat"][0] + rng.normal(0, .2), TRUTH["clon"][0] + rng.normal(0, .3), .25, .5
    else:
        n = len(known)
        m_lat = np.mean([w["lat"] for w in known]) if n else PRIOR["clat"]
        m_lon = np.mean([w["lon"] for w in known]) if n else PRIOR["clon"]
        a = 1 - 0.7 ** n
        clat = PRIOR["clat"] + a * (m_lat - PRIOR["clat"]); clon = PRIOR["clon"] + a * (m_lon - PRIOR["clon"])
        sdl, sdo = max(.4, PRIOR["sdlat"] * .65 ** n), max(.8, PRIOR["sdlon"] * .65 ** n)
    return dict(clat=rng.normal(clat, sdl, S), clon=rng.normal(clon, sdo, S),
                slat=rng.uniform(.35, .65, S), slon=rng.uniform(.8, 1.5, S),
                ncore=_lognorm(rng, 60.0, .5, S), nbg=_lognorm(rng, 1500.0, .4, S))


def density(P, lat, lon):
    c = lambda k: P[k][:, None, None]
    core = c("ncore") / (2 * np.pi * c("slat") * 60 * c("slon") * 60 * COS42) * np.exp(
        -.5 * ((lat[None] - c("clat")) / c("slat")) ** 2 - .5 * ((lon[None] - c("clon")) / c("slon")) ** 2)
    bg = c("nbg") / (2 * np.pi * BG_SD[0] * 60 * BG_SD[1] * 60 * COS42) * np.exp(
        -.5 * ((lat[None] - BG_C[0]) / BG_SD[0]) ** 2 - .5 * ((lon[None] - BG_C[1]) / BG_SD[1]) ** 2)
    return core + bg


def leg_geometry(legs, K=10):
    lat = np.zeros((len(legs), K)); lon = np.zeros((len(legs), K))
    for i, l in enumerate(legs):
        lat[i], lon[i] = segment_points(l["lat_a"], l["lon_a"], l["lat_b"], l["lon_b"], K)
    return lat, lon, np.array([l["distance_nm"] for l in legs]) / K


def encounters(P, legs):
    lat, lon, ds = leg_geometry(legs)
    return W_CORR * (density(P, lat, lon) * ds[None, :, None]).sum(2)       # (S, L)


def p_hit(legs, techs, visibility=VIS_NIGHT):
    """P(détection trop tardive | iceberg sur la route), matrice (L, V)."""
    dreq = SPEEDS * T_REACT_S / 3600.0
    fog = np.array([l["fog_prob"] for l in legs])[:, None]
    dvis = visibility * (1 - 0.5 * fog)
    ph = ndtr(np.log(dreq[None, :] / dvis) / SIGMA)
    if "radar" in techs:
        pr = ndtr(np.log(dreq[None, :] / (RADAR_MED * (1 - .1 * fog))) / SIGMA)
        ph = (1 - RADAR_REL) * ph + RADAR_REL * pr
    return ph


def collision_probs(P, legs, techs, visibility=VIS_NIGHT):
    enc = encounters(P, legs)                                                 # (S, L)
    return 1 - np.exp(-enc[:, :, None] * p_hit(legs, techs, visibility)[None])   # (S, L, V)


# ------------------------------------------------------------------ attributs vitesse x tronçon
def leg_attrs(legs):
    d = np.array([l["distance_nm"] for l in legs])[:, None]
    hs = np.array([l["avg_hs_m"] for l in legs])[:, None]
    t = d / SPEEDS[None]
    fuel = K_FUEL * SPEEDS[None] ** 2 * d
    comfort = (hs / 2.5) ** 2 * (SPEEDS[None] / 21) ** 1.5 * t
    return t, fuel, comfort


def evaluate(legs, vidx, pc):
    """KPI d'un plan (indices de vitesse par tronçon) ; pc = probabilités (S,L,V)."""
    t, fuel, comf = leg_attrs(legs)
    r = np.arange(len(legs))
    route_p = 1 - np.prod(1 - pc[:, r, vidx], axis=1)
    return dict(hours=float(t[r, vidx].sum()), coal_t=float(fuel[r, vidx].sum()), comfort=float(comf[r, vidx].sum()),
                risk_mean=float(route_p.mean()), risk_p95=float(np.quantile(route_p, .95)), risk_p99=float(np.quantile(route_p, .99)))


# ------------------------------------------------------------------ optimisation robuste (CP-SAT)
def optimise(legs, pc_belief, w, deadline_h, eps=0.02, conf=0.90, coal_max=None, speed_caps=None, refs=None, use_chance=True):
    """Choisit une vitesse par tronçon. w = (wT, wF, wR, wC) ; contrainte : P(risque route <= eps) >= conf sur les scénarios."""
    L, V = len(legs), len(SPEEDS)
    t, fuel, comf = leg_attrs(legs)
    risk = pc_belief.mean(0)
    Tr, Fr, Cr, Rr = refs
    m = cp_model.CpModel()
    x = {(i, j): m.NewBoolVar(f"x{i}_{j}") for i in range(L) for j in range(V)}
    for i in range(L):
        m.AddExactlyOne(x[i, j] for j in range(V))
        cap = (speed_caps or {}).get(i)
        for j in range(V):
            if cap is not None and SPEEDS[j] > cap + 1e-9: m.Add(x[i, j] == 0)
    sc = 100000
    cost = lambda i, j: int(round(sc * (w[0] * t[i, j] / Tr + w[1] * fuel[i, j] / Fr + w[3] * comf[i, j] / Cr + w[2] * risk[i, j] / Rr)))
    m.Minimize(sum(cost(i, j) * x[i, j] for i, j in x))
    m.Add(sum(int(round(60 * t[i, j])) * x[i, j] for i, j in x) <= int(deadline_h * 60))
    if coal_max is not None:
        m.Add(sum(int(round(fuel[i, j] * 10)) * x[i, j] for i, j in x) <= int(coal_max * 10))
    if use_chance and eps is not None:
        S = pc_belief.shape[0]; bigM = 10 ** 6; z = [m.NewBoolVar(f"z{s}") for s in range(S)]
        for s in range(S):
            m.Add(sum(int(round(1e6 * pc_belief[s, i, j])) * x[i, j] for i, j in x) <= int(1e6 * eps) + bigM * z[s])
        m.Add(sum(z) <= int(math.floor((1 - conf) * S)))
    sol = cp_model.CpSolver(); sol.parameters.max_time_in_seconds = 10; sol.parameters.num_workers = 4
    st = sol.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return np.array([[j for j in range(V) if sol.Value(x[i, j])][0] for i in range(L)])


def reference_scales(legs):
    t, fuel, comf = leg_attrs(legs)
    j = int(np.where(SPEEDS == 21)[0][0])
    return t[:, j].sum(), fuel[:, j].sum(), comf[:, j].sum(), 0.05


def plan_for(candidates, techs, known, t_h, w, deadline_tol_h, eps, conf, coal_t, seed=7, S=80, visibility=VIS_NIGHT, use_chance=True, hist_speed=HIST_SPEED):
    """Optimise chaque route candidate ; retourne la liste de plans évalués sur la vérité terrain."""
    rng = np.random.default_rng(seed)
    belief = sample_belief(S, rng, known, techs)
    truth = sample_truth(1500, np.random.default_rng(seed + 1))
    out = []
    ref = next((c for c in candidates if c["route_id"] == "SOUTH"), min(candidates, key=lambda c: sum(l["distance_nm"] for l in c["legs"])))
    deadline = sum(l["distance_nm"] for l in ref["legs"]) / hist_speed + deadline_tol_h   # échéance commune à toutes les routes
    for c in candidates:
        legs = c["legs"]
        pcb, pct = collision_probs(belief, legs, techs, visibility), collision_probs(truth, legs, techs, visibility)
        caps = {}
        if "speed_rule" in techs:
            for i, l in enumerate(legs):
                if any(z in {k["id"] for k in known_ice_zones(known)} for z in l["ice_zones"]) and l.get("limit_kn"):
                    caps[i] = l["limit_kn"]
        refs = reference_scales(ref["legs"])   # normalisation commune à toutes les routes
        vidx = optimise(legs, pcb, w, deadline, eps, conf, coal_t, caps, refs, use_chance)
        if vidx is None:
            out.append(dict(route=c["route_id"], name=c["route_name"], feasible=False)); continue
        k = evaluate(legs, vidx, pct)
        out.append(dict(route=c["route_id"], name=c["route_name"], feasible=True, vidx=vidx, speeds=SPEEDS[vidx], legs=legs, refs=refs, **k))
    return out


def known_ice_zones(known):
    return [dict(id="ICE_" + w["id"][2:]) for w in known]


def historical_plan(candidate, techs, seed=7, visibility=VIS_NIGHT):
    legs = candidate["legs"]
    truth = sample_truth(1500, np.random.default_rng(seed + 1))
    vidx = np.full(len(legs), int(np.where(SPEEDS == HIST_SPEED)[0][0]))
    return dict(route=candidate["route_id"], name=candidate["route_name"], feasible=True, vidx=vidx, speeds=SPEEDS[vidx], legs=legs,
                **evaluate(legs, vidx, collision_probs(truth, legs, techs, visibility)))


def best_plan(plans):
    ok = [p for p in plans if p["feasible"]]
    return ok[0] if len(ok) == 1 else (min(ok, key=lambda p: p["_score"]) if ok else None)


def score_plans(plans, w):
    for p in plans:
        if p["feasible"]:
            Tr, Fr, Cr, Rr = p["refs"]
            p["_score"] = w[0] * p["hours"] / Tr + w[1] * p["coal_t"] / Fr + w[3] * p["comfort"] / Cr + w[2] * p["risk_mean"] / Rr
    return plans


# ------------------------------------------------------------------ Pareto
def pareto(candidates, techs, known, deadline_tol_h, coal_t, seed=7, visibility=VIS_NIGHT, step=4):
    pts = []
    for a in range(step + 1):
        for b in range(step + 1 - a):
            for cc in range(step + 1 - a - b):
                wT, wF, wR = a / step, b / step, cc / step
                if wT + wF + wR == 0: continue
                plans = plan_for(candidates, techs, known, 0, (wT, wF, wR, .05), deadline_tol_h, None, 1, coal_t, seed, 40, visibility, use_chance=False)
                plans = score_plans([p for p in plans], (wT, wF, wR, .05))
                bp = best_plan(plans)
                if bp: pts.append(dict(route=bp["route"], hours=bp["hours"], coal_t=bp["coal_t"], risk=bp["risk_mean"], w=(wT, wF, wR)))
    keep = []
    for p in pts:
        if not any(q is not p and q["hours"] <= p["hours"] + 1e-9 and q["coal_t"] <= p["coal_t"] + 1e-9 and q["risk"] <= p["risk"] + 1e-12
                   and (q["hours"], q["coal_t"], q["risk"]) != (p["hours"], p["coal_t"], p["risk"]) for q in pts):
            keep.append(p)
    uniq = {(round(p["hours"], 2), round(p["coal_t"], 1), round(p["risk"], 5)): p for p in keep}
    return list(uniq.values())


# ------------------------------------------------------------------ Rejeu et contrefactuel
def v_crit(visibility=VIS_NIGHT, techs=()):
    d = visibility if "radar" not in techs else RADAR_MED
    return d * 3600.0 / T_REACT_S


def replay(candidate, vidx, berg, techs, visibility=VIS_NIGHT):
    """Rejeu déterministe : l'iceberg connu (validation uniquement) est-il heurté par ce plan ?"""
    res = []
    for i, l in enumerate(candidate["legs"]):
        d = dist_point_segment_nm(berg[0], berg[1], l["lat_a"], l["lon_a"], l["lat_b"], l["lon_b"])
        if d < 0.5:
            ph = float(p_hit([dict(fog_prob=0.0)], techs, visibility)[0, vidx[i]])
            dmed = visibility if "radar" not in techs else RADAR_MED
            late = dmed < SPEEDS[vidx[i]] * T_REACT_S / 3600
            res.append(dict(leg=l["id"], lateral_nm=round(d, 2), speed=float(SPEEDS[vidx[i]]), p_hit=ph, collision_median=late))
    return [min(res, key=lambda r: r["lateral_nm"])] if res else []


def counterfactual_grid(det_candidates, hist_cand, techs, eps, seed=7, visibility=VIS_NIGHT, v_ice_range=(-53.0, -46.0)):
    """Plus petite intervention (ralentir en zone de glace, dévier au sud) qui ramène le risque sous eps."""
    truth = sample_truth(1500, np.random.default_rng(seed + 1))
    rows = []
    jh = int(np.where(SPEEDS == HIST_SPEED)[0][0])
    kh = evaluate(hist_cand["legs"], np.full(len(hist_cand["legs"]), jh), collision_probs(truth, hist_cand["legs"], techs, visibility))
    for c in det_candidates:
        legs = c["legs"]; pc = collision_probs(truth, legs, techs, visibility)
        ice = [i for i, l in enumerate(legs) if min(l["lon_a"], l["lon_b"]) < v_ice_range[1] and max(l["lon_a"], l["lon_b"]) > v_ice_range[0]]
        for j, v in enumerate(SPEEDS):
            if v > HIST_SPEED: continue
            vidx = np.full(len(legs), jh); vidx[ice] = j
            k = evaluate(legs, vidx, pc)
            rows.append(dict(route=c["route_id"], detour_nm=c["detour_nm"], v_ice=float(v), delay_h=k["hours"] - kh["hours"],
                             extra_coal_t=k["coal_t"] - kh["coal_t"],
                             risk=k["risk_mean"], safe=k["risk_mean"] <= eps))
    return rows


# ------------------------------------------------------------------ Shapley
def shapley(value_fn, players=TECHS):
    n = len(players); phi = {p: 0.0 for p in players}
    cache = {}
    def v(S):
        key = frozenset(S)
        if key not in cache: cache[key] = value_fn(key)
        return cache[key]
    for p in players:
        others = [q for q in players if q != p]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                wgt = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
                phi[p] += wgt * (v(S | {p} if isinstance(S, frozenset) else set(S) | {p}) - v(set(S)))
    return phi, cache
