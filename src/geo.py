"""Outils géographiques (milles nautiques)."""
import math
import numpy as np

R_NM = 3440.065


def haversine_nm(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_NM * math.asin(math.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def interp_lat(controls, lon):
    """Latitude d'une route définie par points de contrôle (lat, lon) à longitude décroissante."""
    xs = [c[1] for c in controls][::-1]
    ys = [c[0] for c in controls][::-1]
    return float(np.interp(lon, xs, ys))


def segment_points(lat1, lon1, lat2, lon2, n):
    t = (np.arange(n) + 0.5) / n
    return lat1 + t * (lat2 - lat1), lon1 + t * (lon2 - lon1)


def segment_hits_box(lat1, lon1, lat2, lon2, box, n=41):
    la, lo = lat1 + np.linspace(0, 1, n) * (lat2 - lat1), lon1 + np.linspace(0, 1, n) * (lon2 - lon1)
    return bool(np.any((la >= box[0]) & (la <= box[1]) & (lo >= box[2]) & (lo <= box[3])))


def dist_point_segment_nm(plat, plon, lat1, lon1, lat2, lon2):
    lat0 = (lat1 + lat2) / 2
    c = math.cos(math.radians(lat0)) * 60
    px, py, ax, ay, bx, by = plon * c, plat * 60, lon1 * c, lat1 * 60, lon2 * c, lat2 * 60
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0 if L2 == 0 else max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))
