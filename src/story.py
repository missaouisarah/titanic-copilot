"""Données du dessin interactif « Rejouer la nuit du 14 avril » (carte animée)."""
from __future__ import annotations
import json, pathlib
import numpy as np
from . import model as M, analysis as A, dataset as D
from .geo import dist_point_segment_nm

WIN = dict(lon0=-56.0, lon1=-40.0, lat0=37.5, lat1=45.5)
T0, T1, DT = 8.0, 25.0, 0.1


def _timeline(legs, speeds, k_anchor, t_anchor):
    n = len(legs); t = [0.0] * (n + 1); t[k_anchor] = t_anchor
    for i in range(k_anchor, n): t[i + 1] = t[i] + legs[i]["distance_nm"] / speeds[i]
    for i in range(k_anchor - 1, -1, -1): t[i] = t[i + 1] - legs[i]["distance_nm"] / speeds[i]
    pts = [(legs[0]["lat_a"], legs[0]["lon_a"])] + [(l["lat_b"], l["lon_b"]) for l in legs]
    return np.array(t), np.array(pts)


def _sample(t, pts, speeds, grid, t_stop=None):
    tt = np.minimum(grid, t_stop) if t_stop is not None else grid
    lat, lon = np.interp(tt, t, pts[:, 0]), np.interp(tt, t, pts[:, 1])
    idx = np.clip(np.searchsorted(t, tt, side="right") - 1, 0, len(speeds) - 1)
    spd = np.array(speeds, float)[idx]
    spd[grid >= t[-1]] = 0
    if t_stop is not None: spd[grid >= t_stop] = 0
    return lat, lon, spd


def belief_summary(known, techs):
    """Centre et dispersion de la croyance du bord sur le champ de glace (même logique que model.sample_belief)."""
    n = len(known)
    if "ice_forecast" in techs:
        return [M.TRUTH["clat"][0], M.TRUTH["clon"][0], .25, .5, n]
    m_lat = np.mean([w["lat"] for w in known]) if n else M.PRIOR["clat"]
    m_lon = np.mean([w["lon"] for w in known]) if n else M.PRIOR["clon"]
    a = 1 - 0.7 ** n
    return [M.PRIOR["clat"] + a * (m_lat - M.PRIOR["clat"]), M.PRIOR["clon"] + a * (m_lon - M.PRIOR["clon"]),
            max(.4, M.PRIOR["sdlat"] * .65 ** n), max(.8, M.PRIOR["sdlon"] * .65 ** n), n]


def _berg_field(seed):
    rng = np.random.default_rng(seed)
    P = M.sample_truth(1, rng)
    nc = int(P["ncore"][0]); nb = int(P["nbg"][0])
    core = np.c_[rng.normal(P["clat"][0], P["slat"][0], nc), rng.normal(P["clon"][0], P["slon"][0], nc)]
    bg = np.c_[rng.normal(M.BG_C[0], M.BG_SD[0], nb), rng.normal(M.BG_C[1], M.BG_SD[1], nb)]
    bg = bg[rng.choice(len(bg), size=min(len(bg), 160), replace=False)]   # sous-échantillon pour la lisibilité
    b = np.vstack([core, bg])
    keep = (b[:, 0] > WIN["lat0"]) & (b[:, 0] < WIN["lat1"]) & (b[:, 1] > WIN["lon0"]) & (b[:, 1] < WIN["lon1"])
    return b[keep]


def _clearance(b, legs):
    return min((dist_point_segment_nm(p[0], p[1], l["lat_a"], l["lon_a"], l["lat_b"], l["lon_b"]) for p in b for l in legs), default=99)


def build_story(g, tol, eps, conf, coal, vis, ukc=1.0):
    M.calibrate(g.ship())
    W = g.warnings()
    main = {c["route_id"]: c for c in g.candidate_routes("QUEENSTOWN", ukc, [])}
    south = main["SOUTH"]["legs"]
    k_corner = next(i for i, l in enumerate(south) if l["a"] == "CORNER")
    k_coll = next(i for i, l in enumerate(south) if l["b"] == "COLL")

    sp_h = [M.HIST_SPEED] * len(south)                               # navire de 1912 : route sud, 22,5 nœuds
    th, ph = _timeline(south, sp_h, k_corner, A.CORNER_T_H)
    t_coll = float(th[k_coll + 1])
    grid = np.round(np.arange(T0, T1 + 1e-9, DT), 3)
    h_lat, h_lon, h_spd = _sample(th, ph, sp_h, grid, t_coll)

    r = A.run(g, "CORNER", tuple(M.TECHS), A.PROFILES["Équilibré"], A.CORNER_T_H, tol, eps, conf, coal, vis, True, ukc)
    best = r["best"]                                                 # navire moderne : plan optimisé depuis le Corner
    pre = south[:k_corner]
    if best:
        legs_m = pre + best["legs"]; sp_m = [M.HIST_SPEED] * len(pre) + [float(v) for v in best["speeds"]]; route_m = best["route"]
    else:
        legs_m, sp_m, route_m = south, sp_h, "SOUTH"
    tm, pm = _timeline(legs_m, sp_m, len(pre), A.CORNER_T_H)
    m_lat, m_lon, m_spd = _sample(tm, pm, sp_m, grid)

    fatal = A.BERG
    d_m = min(dist_point_segment_nm(fatal[0], fatal[1], l["lat_a"], l["lon_a"], l["lat_b"], l["lon_b"]) for l in legs_m)
    bergs = None
    for seed in range(60):
        b = _berg_field(seed)
        if _clearance(b, legs_m) >= 3 and _clearance(b, south) >= 3:
            bergs = b; break
    if bergs is None: bergs = _berg_field(0)

    hrs_b = np.arange(8, 25.01, 0.25)
    belief = {"h": [belief_summary(M.known_warnings(W, h, ()), ()) for h in hrs_b],
              "m": [belief_summary(M.known_warnings(W, h, M.TECHS), M.TECHS) for h in hrs_b]}
    hrs_a = np.arange(8, 25.01, 0.5)
    alert = dict(hours=hrs_a.tolist(), h=[A.alert_level(g, (), h, visibility=vis)["collision"] for h in hrs_a],
                 m=[A.alert_level(g, tuple(M.TECHS), h, visibility=vis)["collision"] for h in hrs_a])

    routes = []
    for rid, c in main.items():
        routes.append(dict(id=rid, name=c["route_name"], kind="alt",
                           pts=[[c["legs"][0]["lat_a"], c["legs"][0]["lon_a"]]] + [[l["lat_b"], l["lon_b"]] for l in c["legs"]]))
    for c in g.candidate_routes("CORNER", ukc, []):
        if c["route_id"].startswith("DET"):
            routes.append(dict(id=c["route_id"], name=c["route_name"], kind="alt",
                               pts=[[c["legs"][0]["lat_a"], c["legs"][0]["lon_a"]]] + [[l["lat_b"], l["lon_b"]] for l in c["legs"]]))
    for rt in routes:
        if rt["id"] == "SOUTH": rt["kind"] = "both" if route_m == "SOUTH" else "hist"
        elif rt["id"] == route_m: rt["kind"] = "modern"
    nodes = [dict(id=k, name=v["name"], lat=v["lat"], lon=v["lon"]) for k, v in g.waypoints().items()
             if WIN["lat0"] < v["lat"] < WIN["lat1"] and WIN["lon0"] < v["lon"] < WIN["lon1"]]
    return dict(win=WIN, t0=T0, t1=T1, dt=DT, corner_t=A.CORNER_T_H, routes=routes, nodes=nodes, route_modern=route_m,
                zones=[dict(id=z["id"], lat_min=z["lat_min"], lat_max=z["lat_max"], lon_min=z["lon_min"], lon_max=z["lon_max"]) for z in D.ICE_ZONES],
                bergs=np.round(bergs, 3).tolist(), fatal=list(fatal),
                hist=dict(lat=np.round(h_lat, 3).tolist(), lon=np.round(h_lon, 3).tolist(), spd=h_spd.tolist(), t_coll=t_coll),
                modern=dict(lat=np.round(m_lat, 3).tolist(), lon=np.round(m_lon, 3).tolist(), spd=m_spd.tolist(), route=route_m,
                            min_dist_nm=round(d_m, 1), arrival_extra_h=round(float(tm[-1] - th[-1]), 1),
                            coal_t=round(best["coal_t"]) if best else None, risk=round(best["risk_mean"] * 100, 2) if best else None),
                belief=belief, alert=alert,
                warnings=[dict(id=w["id"], sender=w["sender"], t=w["t_recv_h"], lat=w["lat"], lon=w["lon"], text=w["text"], t_cap=w["t_captain_h"]) for w in W])


def render_html(data):
    tpl = (pathlib.Path(__file__).parent / "story_template.html").read_text(encoding="utf-8")
    return tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False))
