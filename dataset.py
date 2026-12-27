"""Jeu de données du projet : source unique pour le chargement Neo4j et le mode hors-ligne.

ATTENTION : les valeurs marquées (hyp.) sont des hypothèses de modélisation ou des ordres de
grandeur à recouper avec des sources (Encyclopedia Titanica, enquêtes britannique et américaine de 1912).
Les heures et positions des messages de glace sont approximatives et reconstituées.
"""
from .geo import haversine_nm, bearing_deg, interp_lat, segment_hits_box

# --------------------------------------------------------------------------- Navire
SHIP = dict(
    id="TITANIC", name="RMS Titanic", ship_class="Olympic", length_m=269.1, beam_m=28.2, draft_m=10.5,
    displacement_t=52310, max_speed_kn=23.0, service_speed_kn=21.0, power_hp=46000,
    coal_bunker_t=5900,            # soutes au départ (hyp.)
    coal_t_per_day_service=650,    # consommation à 21 nœuds (hyp., sert à calibrer la loi cubique)
    persons_on_board=2224, lifeboat_cap=1178, lifeboats=20, has_radar=False,
)
COMFORT = dict(id="CP_TITANIC", max_hs_m=4.0, max_roll_deg=8.0, max_msi_pct=10.0)  # seuils modernes (hyp.)

# --------------------------------------------------------------------------- Ports
PORTS = [
    dict(id="SOUTHAMPTON", name="Southampton", country="Royaume-Uni", lat=50.90, lon=-1.40, max_draft_m=12.2, anchorage_only=False),
    dict(id="CHERBOURG", name="Cherbourg", country="France", lat=49.65, lon=-1.62, max_draft_m=12.0, anchorage_only=True),
    dict(id="QUEENSTOWN", name="Queenstown (Cobh)", country="Irlande", lat=51.85, lon=-8.30, max_draft_m=14.0, anchorage_only=True),
    dict(id="NYC", name="New York", country="États-Unis", lat=40.70, lon=-74.01, max_draft_m=12.2, anchorage_only=False),
    dict(id="HALIFAX", name="Halifax (refuge)", country="Canada", lat=44.65, lon=-63.57, max_draft_m=13.0, anchorage_only=False),
    dict(id="ST_JOHNS", name="Saint-Jean de Terre-Neuve (refuge)", country="Canada", lat=47.56, lon=-52.71, max_draft_m=9.5, anchorage_only=False),
]

# --------------------------------------------------------------------------- Routes
LONS = [-9.6, -20, -30, -40, -47, -48.5, -49.95, -51.4, -53, -57, -61, -65, -69.6]
FASTNET, NANT, AMBROSE = (51.4, -9.6), (40.6, -69.6), (40.45, -73.8)
DETOURS = [30, 60, 90, 120, 150, 180]       # déport sud (nm) à partir du « Corner »
CONTROLS = {
    "NORTH": [(51.4, -9.6), (48.0, -30.0), (45.5, -47.0), (44.5, -50.0), (40.6, -69.6)],
    "SOUTH": [(51.4, -9.6), (42.0, -47.0), (41.73, -49.95), (40.6, -69.6)],
    "EXTRA_SOUTH": [(51.4, -9.6), (38.5, -47.0), (40.6, -69.6)],
}
for d in DETOURS:
    CONTROLS[f"DET{d}"] = [(42.0, -47.0), (41.73 - d / 60, -49.95), (40.6, -69.6)]
ROUTE_INFO = {
    "NORTH": ("Route nord (grand cercle)", "full"), "SOUTH": ("Route sud historique (via le Corner)", "full"),
    "EXTRA_SOUTH": ("Route extra-sud (+180 nm)", "full"),
    **{f"DET{d}": (f"Déport sud de {d} nm depuis le Corner", "continuation") for d in DETOURS},
}


def _wp_id(rid, lon):
    if lon == -9.6: return "FASTNET"
    if lon == -69.6: return "NANT"
    if lon == -47 and (rid == "SOUTH" or rid.startswith("DET")): return "CORNER"
    if lon == -49.95 and rid == "SOUTH": return "COLL"
    return f"{rid}_{abs(lon):g}W"


WP_NAMES = {"FASTNET": "Fastnet (sortie d'Irlande)", "CORNER": "Le « Corner » 42°N 47°W", "COLL": "Position de la collision (reconstituée)",
            "NANT": "Nantucket Lightship", "AMBROSE": "Ambrose Lightship", "QUEENSTOWN": "Queenstown", "NYC": "New York"}

WAYPOINTS, LEGS, ROUTES, HAS_LEG = {}, {}, [], []


def _wp(i, lat, lon, port=False):
    WAYPOINTS.setdefault(i, dict(id=i, name=WP_NAMES.get(i, i.replace("_", " ")), lat=lat, lon=lon, is_port=port))


def _leg(a, b, depth=4000.0):
    lid = f"{a}>{b}"
    if lid not in LEGS:
        A, B = WAYPOINTS[a], WAYPOINTS[b]
        LEGS[lid] = dict(id=lid, a=a, b=b, distance_nm=round(haversine_nm(A["lat"], A["lon"], B["lat"], B["lon"]), 1),
                         heading_deg=round(bearing_deg(A["lat"], A["lon"], B["lat"], B["lon"]), 1), min_depth_m=depth)
    return lid


_wp("QUEENSTOWN", 51.85, -8.30, True); _wp("NYC", 40.70, -74.01, True); _wp("AMBROSE", *AMBROSE)
for rid, ctrl in CONTROLS.items():
    ids = []
    if rid in ("NORTH", "SOUTH", "EXTRA_SOUTH"):
        ids.append("QUEENSTOWN")
    lons = [l for l in LONS if (l <= -47 if rid.startswith("DET") else True)]
    for lon in lons:
        lat = FASTNET[0] if lon == -9.6 else interp_lat(ctrl, lon)
        w = _wp_id(rid, lon); _wp(w, round(lat, 3), lon); ids.append(w)
    ids += ["AMBROSE", "NYC"]
    legs = []
    for a, b in zip(ids[:-1], ids[1:]):
        depth = 12.2 if b == "NYC" else (40.0 if b == "AMBROSE" else 4000.0)
        legs.append(_leg(a, b, depth))
    name, kind = ROUTE_INFO[rid]
    ROUTES.append(dict(id=rid, name=name, kind=kind))
    HAS_LEG += [dict(route=rid, leg=l, order=i + 1) for i, l in enumerate(legs)]

# --------------------------------------------------------------------------- Zones météo (climatologie d'avril, hyp.)
WEATHER_ZONES = [
    dict(id="WZ_EAST", name="Atlantique est", lon_min=-30, lon_max=-8, avg_hs_m=3.0, wind_kn=18, fog_prob=0.10, sea_temp_c=10),
    dict(id="WZ_CENTRAL", name="Atlantique central", lon_min=-47, lon_max=-30, avg_hs_m=2.8, wind_kn=17, fog_prob=0.12, sea_temp_c=8),
    dict(id="WZ_BANKS", name="Grands Bancs (courant du Labrador)", lon_min=-62, lon_max=-47, avg_hs_m=2.3, wind_kn=14, fog_prob=0.35, sea_temp_c=-1),
    dict(id="WZ_COAST", name="Plateau continental américain", lon_min=-75, lon_max=-62, avg_hs_m=1.8, wind_kn=13, fog_prob=0.20, sea_temp_c=7),
]

# --------------------------------------------------------------------------- Messages de glace (reconstitués)
WARNINGS = [
    dict(id="W_CARONIA", sender="Caronia", t_recv_h=9.0, lat=42.0, lon=-50.0, delivered_1912=True,
         text="Icebergs, growlers et banquise vers 42°N, 49-51°W (observation du 12 avril)"),
    dict(id="W_AMERIKA", sender="Amerika", t_recv_h=13.5, lat=41.45, lon=-50.13, delivered_1912=False,
         text="Deux gros icebergs vers 41°27'N, 50°08'W (adressé à l'Hydrographic Office)"),
    dict(id="W_BALTIC", sender="Baltic", t_recv_h=13.7, lat=41.85, lon=-49.8, delivered_1912=True,
         text="Vaste champ de glace et icebergs vers 41°51'N, 49-50°W (relais d'un autre navire)"),
    dict(id="W_MESABA", sender="Mesaba", t_recv_h=21.7, lat=41.7, lon=-49.75, delivered_1912=False,
         text="Banquise épaisse et nombreux gros icebergs, 41°25'-42°N, 49°-50°30'W"),
    dict(id="W_CALIFORNIAN", sender="Californian", t_recv_h=22.9, lat=42.05, lon=-49.15, delivered_1912=False,
         text="Navire stoppé, cerné par la glace (message interrompu par l'opérateur du Titanic)"),
]
PERSONS = [
    dict(id="RADIO", name="Opérateurs radio (Phillips / Bride)", role="radio"),
    dict(id="BRIDGE", name="Officier de quart", role="officer"),
    dict(id="SMITH", name="Capitaine E. J. Smith", role="captain"),
    dict(id="ISMAY", name="J. B. Ismay (armateur)", role="owner"),
]
DELIVERIES = [  # (message, personne, heure de réception en heures depuis 00 h le 14 avril)
    ("W_CARONIA", "RADIO", 9.0), ("W_CARONIA", "BRIDGE", 9.1), ("W_CARONIA", "SMITH", 9.25),
    ("W_AMERIKA", "RADIO", 13.5), ("W_BALTIC", "RADIO", 13.7), ("W_BALTIC", "SMITH", 13.8), ("W_BALTIC", "ISMAY", 14.0),
    ("W_MESABA", "RADIO", 21.7), ("W_CALIFORNIAN", "RADIO", 22.9),
]
for w in WARNINGS:
    w["t_captain_h"] = next((t for m, p, t in DELIVERIES if m == w["id"] and p == "SMITH"), None)
    w["box"] = (w["lat"] - 0.6, w["lat"] + 0.6, w["lon"] - 1.0, w["lon"] + 1.0)

ICE_ZONES = [dict(id="ICE_" + w["id"][2:], warning=w["id"], lat_min=w["box"][0], lat_max=w["box"][1],
                  lon_min=w["box"][2], lon_max=w["box"][3]) for w in WARNINGS]

# --------------------------------------------------------------------------- Réglementation et technologies
REGULATIONS = [
    dict(id="REG_BOT_1894", name="Merchant Shipping Act 1894 (Board of Trade)", year=1894, kind="lifeboats",
         required_capacity_for_gt=1060, max_speed_kn=None, after_titanic=False),
    dict(id="REG_SOLAS_1914", name="SOLAS 1914 : canots pour tous, veille radio, patrouille des glaces", year=1914, kind="lifeboats",
         required_capacity_for_gt=None, max_speed_kn=None, after_titanic=True),
    dict(id="REG_COLREG_R6", name="COLREG 1972, règle 6 : vitesse de sécurité (modélisée : 12 nœuds en zone de glace signalée)", year=1972,
         kind="speed", required_capacity_for_gt=None, max_speed_kn=12.0, after_titanic=True),
    dict(id="REG_SOLAS_1974", name="SOLAS 1974 : radar et équipements de veille obligatoires", year=1974, kind="equipment",
         required_capacity_for_gt=None, max_speed_kn=None, after_titanic=True),
]
TECHNOLOGIES = [
    dict(id="radar", name="Radar de navigation", year=1940, desc="Détection des icebergs à 1,5 nm (médiane), fiabilité 90 % (hyp.)", reg="REG_SOLAS_1974"),
    dict(id="ice_forecast", name="Prévision glace (patrouille + satellite)", year=1914, desc="Réduit l'incertitude sur la position du champ de glace", reg=None),
    dict(id="speed_rule", name="Règle de vitesse de sécurité", year=1972, desc="Limite à 12 nœuds dans les zones de glace connues", reg="REG_COLREG_R6"),
    dict(id="radio_priority", name="Veille radio prioritaire", year=1914, desc="Tous les avertissements de glace atteignent le pont immédiatement", reg="REG_SOLAS_1914"),
]
SCENARIO_WORLDS = {
    "1912": dict(name="Monde 1912", regs=["REG_BOT_1894"], techs=[]),
    "MODERN": dict(name="Monde moderne", regs=["REG_SOLAS_1914", "REG_COLREG_R6", "REG_SOLAS_1974"], techs=[t["id"] for t in TECHNOLOGIES]),
}

# --------------------------------------------------------------------------- Liens de franchissement (CROSSES)
def _zone_for(leg):
    A, B = WAYPOINTS[leg["a"]], WAYPOINTS[leg["b"]]
    lon = (A["lon"] + B["lon"]) / 2
    for z in WEATHER_ZONES:
        if z["lon_min"] <= lon < z["lon_max"]:
            return z["id"]
    return "WZ_COAST"


for lg in LEGS.values():
    A, B = WAYPOINTS[lg["a"]], WAYPOINTS[lg["b"]]
    lg["weather_zone"] = _zone_for(lg)
    lg["ice_zones"] = [z["id"] for z in ICE_ZONES
                       if segment_hits_box(A["lat"], A["lon"], B["lat"], B["lon"], (z["lat_min"], z["lat_max"], z["lon_min"], z["lon_max"]))]
