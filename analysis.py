"""Orchestration : relie le graphe (Neo4j) aux modèles de RO pour alimenter le tableau de bord."""
from __future__ import annotations
import numpy as np
from . import model as M

CORNER_T_H = 17.83                       # le Titanic passe le Corner vers 17 h 50 le 14 avril
BERG = (41.7325, -49.9469)               # épave : sert UNIQUEMENT à la validation (rejeu), jamais comme entrée du modèle
REG_OF_TECH = {"speed_rule": "REG_COLREG_R6"}
PROFILES = {
    "Culture de la vitesse (1912)": (0.68, 0.20, 0.02, 0.10),
    "Économique": (0.20, 0.65, 0.05, 0.10),
    "Équilibré": (0.40, 0.20, 0.30, 0.10),
    "Prudent": (0.30, 0.10, 0.50, 0.10),
}


def active_regs(techs):
    return [REG_OF_TECH[t] for t in techs if t in REG_OF_TECH]


def candidates(g, start, techs, ukc=1.0):
    M.calibrate(g.ship())
    return g.candidate_routes(start, ukc, active_regs(techs))


def run(g, start, techs, w, t_h, tol_h, eps, conf, coal_t, visibility, use_chance, ukc=1.0, seed=7):
    cands = candidates(g, start, techs, ukc)
    known = M.known_warnings(g.warnings(), t_h, techs)
    plans = M.score_plans(M.plan_for(cands, techs, known, t_h, w, tol_h, eps, conf, coal_t, seed, 80, visibility, use_chance), w)
    return dict(plans=plans, best=M.best_plan(plans), known=known, candidates=cands)


def historical(g, start, techs, visibility, ukc=1.0, seed=7):
    cands = candidates(g, start, techs, ukc)
    hist = next(c for c in cands if c["route_id"] == "SOUTH")
    return M.historical_plan(hist, techs, seed, visibility), hist


def shapley_risk(g, w, tol_h, coal_t, visibility, start="CORNER", t_h=CORNER_T_H, ukc=1.0):
    """Valeur d'une coalition S = réduction du risque de collision (points de %) par rapport à aucune technologie."""
    base = {}
    def risk(S):
        r = run(g, start, tuple(S), w, t_h, tol_h, None, 1, coal_t, visibility, False, ukc)
        return r["best"]["risk_mean"] if r["best"] else 1.0
    r0 = risk(())
    phi, cache = M.shapley(lambda S: r0 - risk(tuple(sorted(S))))
    return phi, {tuple(sorted(k)): v for k, v in cache.items()}, r0


def compliance(ship, world_regs, techs, plan_speeds=None, plan_legs=None, known_zone_ids=()):
    """Vérification de conformité du navire et du plan (liste de contrôles)."""
    rows = []
    ids = {r["id"] for r in world_regs}
    persons, boats = ship["persons_on_board"], ship["lifeboat_cap"]
    if "REG_BOT_1894" in ids:
        rows.append(("Canots (Board of Trade 1894, navires > 10 000 t)", boats >= 1060, f"{boats} places pour 1 060 requises"))
    if "REG_SOLAS_1914" in ids:
        rows.append(("Canots pour 100 % des personnes (SOLAS 1914)", boats >= persons, f"{boats} places pour {persons} personnes"))
        rows.append(("Priorité aux messages de sécurité sur le trafic privé", "radio_priority" in techs, "veille radio prioritaire" if "radio_priority" in techs else "trafic de passagers traité en priorité en 1912"))
    if "REG_SOLAS_1974" in ids:
        rows.append(("Radar de navigation à bord (SOLAS 1974)", ship.get("has_radar") or "radar" in techs, "radar installé" if "radar" in techs else "aucun radar en 1912"))
    sp = [r for r in world_regs if r.get("max_speed_kn")]
    if sp and plan_speeds is not None:
        lim = sp[0]["max_speed_kn"]; bad = [l["id"] for l, v in zip(plan_legs, plan_speeds) if l["ice_zones"] and any(z in known_zone_ids for z in l["ice_zones"]) and v > lim]
        rows.append((f"Vitesse <= {lim:g} nœuds en zone de glace signalée (COLREG r.6 modélisée)", not bad, "respectée" if not bad else f"dépassée sur {len(bad)} tronçon(s)"))
    return rows


# ------------------------------------------------------------------ chronologie d'alerte (curseur temporel)
def _track(g):
    legs = next(c for c in g.candidate_routes("QUEENSTOWN", 1.0, []) if c["route_id"] == "SOUTH")["legs"]
    cum = np.concatenate([[0], np.cumsum([l["distance_nm"] for l in legs])])
    i_corner = next(i for i, l in enumerate(legs) if l["a"] == "CORNER")
    return legs, cum, cum[i_corner]


def ship_position(g, t_h):
    """Position du Titanic à l'heure t_h (Corner à 17 h 50, 22,5 nœuds constants), sur la route sud."""
    legs, cum, d_corner = _track(g)
    d = float(np.clip(d_corner + (t_h - CORNER_T_H) * M.HIST_SPEED, 0, cum[-1] - 1e-6))
    i = int(np.searchsorted(cum, d, side="right") - 1); f = (d - cum[i]) / legs[i]["distance_nm"]; l = legs[i]
    return l["lat_a"] + f * (l["lat_b"] - l["lat_a"]), l["lon_a"] + f * (l["lon_b"] - l["lon_a"]), d


def alert_level(g, techs, t_h, horizon_nm=200.0, visibility=M.VIS_NIGHT, seed=7, S=60):
    """Risque de collision estimé par le bord sur les prochains milles, à 22,5 nœuds."""
    legs, cum, _ = _track(g)
    _, _, d = ship_position(g, t_h)
    known = M.known_warnings(g.warnings(), t_h, techs)
    belief = M.sample_belief(S, np.random.default_rng(seed), known, techs)
    pc = M.collision_probs(belief, legs, techs, visibility)[:, :, int(np.where(M.SPEEDS == M.HIST_SPEED)[0][0])].mean(0)
    enc = M.encounters(belief, legs).mean(0)
    surv, expo = 1.0, 0.0
    for i, l in enumerate(legs):
        a, b = cum[i], cum[i + 1]
        frac = max(0.0, min(b, d + horizon_nm) - max(a, d)) / (b - a)
        surv *= 1 - pc[i] * frac; expo += enc[i] * frac
    return dict(collision=1 - surv, exposure=1 - float(np.exp(-expo)), known=known)


def alert_timeline(g, techs, hours):
    return [alert_level(g, techs, h) for h in hours]
