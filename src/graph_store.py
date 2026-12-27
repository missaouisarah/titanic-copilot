"""Accès au graphe de connaissances : Neo4j (Cypher) ou, à défaut, copie locale équivalente.

Les deux modes renvoient exactement les mêmes structures, donc le reste de l'application ne change pas.
"""
from __future__ import annotations
import os
from . import dataset as D

QUERIES = {
"routes_candidates": """// Routes admissibles depuis un point de départ, avec contraintes du navire
MATCH (r:Route)-[h0:HAS_LEG]->(:Leg)-[:DEPARTS_FROM]->(:Waypoint {id:$start})
WHERE NOT EXISTS { MATCH (r)-[:HAS_LEG]->(x:Leg) WHERE x.min_depth_m < $min_depth }
MATCH (r)-[h:HAS_LEG]->(l:Leg) WHERE h.order >= h0.order
MATCH (l)-[:DEPARTS_FROM]->(a:Waypoint), (l)-[:ARRIVES_AT]->(b:Waypoint)
OPTIONAL MATCH (l)-[:CROSSES]->(z:WeatherZone)
OPTIONAL MATCH (l)-[:CROSSES]->(iz:IceZone)
OPTIONAL MATCH (reg:Regulation)-[:APPLIES_TO]->(iz)
  WHERE reg.id IN $active_regs AND reg.max_speed_kn IS NOT NULL
WITH r, h, l, a, b, z, collect(DISTINCT iz.id) AS ice_zones, min(reg.max_speed_kn) AS limit_kn
RETURN r.id AS route_id, r.name AS route_name, h.order AS ord, l.id AS leg_id, a.id AS a, b.id AS b,
       a.lat AS lat_a, a.lon AS lon_a, b.lat AS lat_b, b.lon AS lon_b,
       l.distance_nm AS distance_nm, l.heading_deg AS heading_deg, l.min_depth_m AS min_depth_m,
       z.id AS zone, z.avg_hs_m AS avg_hs_m, z.fog_prob AS fog_prob, z.sea_temp_c AS sea_temp_c,
       ice_zones, limit_kn
ORDER BY route_id, ord""",
"ports_compatibles": """// Ports compatibles avec le tirant d'eau du navire (marge sous quille ukc)
MATCH (s:Ship {id:$ship}), (p:Port)
RETURN p.id AS id, p.name AS name, p.country AS country, p.lat AS lat, p.lon AS lon,
       p.max_draft_m AS max_draft_m, p.anchorage_only AS anchorage_only,
       p.max_draft_m >= s.draft_m + $ukc AS draft_ok
ORDER BY p.name""",
"flux_information": """// Chemin suivi par chaque avertissement de glace jusqu'au pont
MATCH (w:Warning)-[:EMITTED_BY]->(v:Vessel)
OPTIONAL MATCH (w)-[d:DELIVERED_TO]->(p:Person)
WITH w, v, collect({person: p.id, name: p.name, role: p.role, t_h: d.t_h}) AS path
RETURN w.id AS id, v.name AS sender, w.t_recv_h AS t_recv_h, w.lat AS lat, w.lon AS lon,
       w.text AS text, w.delivered_1912 AS delivered_1912, path
ORDER BY t_recv_h""",
"messages_perdus": """// Avertissements qui n'ont jamais atteint le capitaine
MATCH (w:Warning)
WHERE NOT (w)-[:DELIVERED_TO]->(:Person {role:'captain'})
RETURN w.id AS message, w.t_recv_h AS recu_a_bord_h""",
"regles_applicables": """// Règles applicables à un monde (1912 ou moderne) et zones visées
MATCH (sc:Scenario {id:$world})-[:ENFORCES]->(reg:Regulation)
OPTIONAL MATCH (reg)-[:APPLIES_TO]->(t)
RETURN reg.id AS id, reg.name AS name, reg.year AS year, reg.max_speed_kn AS max_speed_kn,
       reg.kind AS kind, collect(DISTINCT labels(t)[0]) AS cible
ORDER BY reg.year""",
"zones_meteo": """MATCH (z:WeatherZone) RETURN z.id AS id, z.name AS name, z.avg_hs_m AS avg_hs_m, z.fog_prob AS fog_prob,
       z.wind_kn AS wind_kn, z.sea_temp_c AS sea_temp_c ORDER BY z.lon_min""",
}


class GraphStore:
    def __init__(self, uri=None, user=None, password=None):
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "titanic1912")
        self.driver, self.mode, self.error = None, "local", None
        try:
            from neo4j import GraphDatabase
            drv = GraphDatabase.driver(self.uri, auth=(self.user, self.password), connection_timeout=3)
            drv.verify_connectivity()
            with drv.session() as s:
                n = s.run("MATCH (n:Ship) RETURN count(n) AS n").single()["n"]
            if n > 0:
                self.driver, self.mode = drv, "neo4j"
            else:
                self.error = "Connecté à Neo4j mais le graphe est vide : lancez scripts/load_neo4j.py"
        except Exception as e:                        # noqa: BLE001
            self.error = f"Neo4j indisponible ({type(e).__name__}) : copie locale du graphe utilisée"

    # ------------------------------------------------------------------ utilitaires
    def _run(self, name, **params):
        with self.driver.session() as s:
            return [r.data() for r in s.run(QUERIES[name], **params)]

    def run_cypher(self, query, **params):
        if self.mode != "neo4j":
            raise RuntimeError("Console Cypher disponible uniquement avec Neo4j connecté.")
        with self.driver.session() as s:
            return [r.data() for r in s.run(query, **params)]

    def stats(self):
        if self.mode == "neo4j":
            return self.run_cypher("MATCH (n) UNWIND labels(n) AS l RETURN l AS label, count(*) AS n ORDER BY n DESC")
        cnt = {"Waypoint": len(D.WAYPOINTS), "Leg": len(D.LEGS), "Route": len(D.ROUTES), "WeatherZone": len(D.WEATHER_ZONES),
               "IceZone": len(D.ICE_ZONES), "Warning": len(D.WARNINGS), "Regulation": len(D.REGULATIONS),
               "Technology": len(D.TECHNOLOGIES), "Person": len(D.PERSONS), "Port": len(D.PORTS), "Ship": 1}
        return [{"label": k, "n": v} for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])]

    # ------------------------------------------------------------------ requêtes métier
    def ship(self):
        if self.mode == "neo4j":
            return self.run_cypher("MATCH (s:Ship {id:'TITANIC'}) RETURN s{.*} AS s")[0]["s"]
        return dict(D.SHIP)

    def comfort_profile(self):
        return dict(D.COMFORT)

    def ports(self, ukc=1.0):
        if self.mode == "neo4j":
            return self._run("ports_compatibles", ship="TITANIC", ukc=ukc)
        return [dict(id=p["id"], name=p["name"], country=p["country"], lat=p["lat"], lon=p["lon"], max_draft_m=p["max_draft_m"],
                     anchorage_only=p["anchorage_only"], draft_ok=p["max_draft_m"] >= D.SHIP["draft_m"] + ukc)
                for p in sorted(D.PORTS, key=lambda p: p["name"])]

    def candidate_routes(self, start="QUEENSTOWN", ukc=1.0, active_regs=()):
        min_depth = self.ship()["draft_m"] + ukc
        if self.mode == "neo4j":
            rows = self._run("routes_candidates", start=start, min_depth=min_depth, active_regs=list(active_regs))
        else:
            rows = []
            for r in D.ROUTES:
                legs = sorted([h for h in D.HAS_LEG if h["route"] == r["id"]], key=lambda h: h["order"])
                first = next((h["order"] for h in legs if D.LEGS[h["leg"]]["a"] == start), None)
                if first is None or any(D.LEGS[h["leg"]]["min_depth_m"] < min_depth for h in legs):
                    continue
                for h in legs:
                    if h["order"] < first: continue
                    l = D.LEGS[h["leg"]]; A, B = D.WAYPOINTS[l["a"]], D.WAYPOINTS[l["b"]]
                    z = next(z for z in D.WEATHER_ZONES if z["id"] == l["weather_zone"])
                    lim = [g["max_speed_kn"] for g in D.REGULATIONS if g["id"] in active_regs and g["max_speed_kn"] and l["ice_zones"]]
                    rows.append(dict(route_id=r["id"], route_name=r["name"], ord=h["order"], leg_id=l["id"], a=l["a"], b=l["b"],
                                     lat_a=A["lat"], lon_a=A["lon"], lat_b=B["lat"], lon_b=B["lon"], distance_nm=l["distance_nm"],
                                     heading_deg=l["heading_deg"], min_depth_m=l["min_depth_m"], zone=z["id"], avg_hs_m=z["avg_hs_m"],
                                     fog_prob=z["fog_prob"], sea_temp_c=z["sea_temp_c"], ice_zones=list(l["ice_zones"]),
                                     limit_kn=min(lim) if lim else None))
        out = {}
        for r in rows:
            c = out.setdefault(r["route_id"], dict(route_id=r["route_id"], route_name=r["route_name"], legs=[],
                                                   detour_nm=int(r["route_id"][3:]) if r["route_id"].startswith("DET") else 0))
            c["legs"].append({**r, "id": r["leg_id"]})
        return list(out.values())

    def warnings(self):
        if self.mode == "neo4j":
            rows = self._run("flux_information")
            for r in rows:
                r["path"] = [p for p in r["path"] if p.get("person")]
        else:
            rows = []
            for w in D.WARNINGS:
                path = [dict(person=p, name=next(q["name"] for q in D.PERSONS if q["id"] == p),
                             role=next(q["role"] for q in D.PERSONS if q["id"] == p), t_h=t)
                        for m, p, t in D.DELIVERIES if m == w["id"]]
                rows.append(dict(id=w["id"], sender=w["sender"], t_recv_h=w["t_recv_h"], lat=w["lat"], lon=w["lon"], text=w["text"],
                                 delivered_1912=w["delivered_1912"], path=path))
        for r in rows:
            r["t_captain_h"] = next((p["t_h"] for p in r["path"] if p["role"] == "captain"), None)
        return rows

    def regulations(self, world):
        if self.mode == "neo4j":
            return self._run("regles_applicables", world=world)
        ids = D.SCENARIO_WORLDS[world]["regs"]
        tgt = {"REG_BOT_1894": ["Ship"], "REG_SOLAS_1914": ["Ship"], "REG_COLREG_R6": ["IceZone"], "REG_SOLAS_1974": ["Ship"]}
        return [dict(id=g["id"], name=g["name"], year=g["year"], max_speed_kn=g["max_speed_kn"], kind=g["kind"], cible=tgt[g["id"]])
                for g in sorted(D.REGULATIONS, key=lambda g: g["year"]) if g["id"] in ids]

    def weather_zones(self):
        if self.mode == "neo4j":
            return self._run("zones_meteo")
        return [dict(id=z["id"], name=z["name"], avg_hs_m=z["avg_hs_m"], fog_prob=z["fog_prob"], wind_kn=z["wind_kn"], sea_temp_c=z["sea_temp_c"])
                for z in sorted(D.WEATHER_ZONES, key=lambda z: z["lon_min"])]

    def technologies(self):
        return list(D.TECHNOLOGIES)

    def waypoints(self):
        return dict(D.WAYPOINTS)

    # ------------------------------------------------------------------ chargement
    def load(self, driver):
        def clean(d, drop=()):
            return {k: v for k, v in d.items() if k not in drop and not isinstance(v, (list, tuple, dict))}
        with driver.session() as s:
            s.run("MATCH (n) DETACH DELETE n")
            for lab in ["Ship", "Waypoint", "Leg", "Route", "WeatherZone", "IceZone", "Warning", "Regulation", "Technology", "Person", "Vessel", "Scenario", "Event", "ComfortProfile"]:
                s.run(f"CREATE CONSTRAINT {lab.lower()}_id IF NOT EXISTS FOR (n:{lab}) REQUIRE n.id IS UNIQUE")
            s.run("MERGE (n:Ship {id:$id}) SET n += $p", id=D.SHIP["id"], p=clean(D.SHIP))
            s.run("MERGE (c:ComfortProfile {id:$id}) SET c += $p WITH c MATCH (s:Ship {id:'TITANIC'}) MERGE (s)-[:HAS_COMFORT_LIMITS]->(c)", id=D.COMFORT["id"], p=clean(D.COMFORT))
            s.run("UNWIND $rows AS r MERGE (w:Waypoint {id:r.id}) SET w += r", rows=[clean(w) for w in D.WAYPOINTS.values()])
            for p in D.PORTS:
                s.run("MERGE (w:Waypoint {id:$id}) SET w:Port, w += $p", id=p["id"], p=clean(p))
            s.run("UNWIND $rows AS r MERGE (z:WeatherZone {id:r.id}) SET z += r", rows=[clean(z) for z in D.WEATHER_ZONES])
            s.run("UNWIND $rows AS r MERGE (z:IceZone {id:r.id}) SET z += r", rows=[clean(z) for z in D.ICE_ZONES])
            s.run("UNWIND $rows AS r MERGE (x:Route {id:r.id}) SET x += r", rows=[clean(r) for r in D.ROUTES])
            s.run("UNWIND $rows AS r MERGE (x:Leg {id:r.id}) SET x += r", rows=[clean(l, ("a", "b")) for l in D.LEGS.values()])
            s.run("""UNWIND $rows AS r MATCH (l:Leg {id:r.id}) MATCH (a:Waypoint {id:r.a}), (b:Waypoint {id:r.b})
                     MERGE (l)-[:DEPARTS_FROM]->(a) MERGE (l)-[:ARRIVES_AT]->(b)""", rows=[dict(id=l["id"], a=l["a"], b=l["b"]) for l in D.LEGS.values()])
            s.run("UNWIND $rows AS r MATCH (x:Route {id:r.route}), (l:Leg {id:r.leg}) MERGE (x)-[h:HAS_LEG]->(l) SET h.order = r.order", rows=D.HAS_LEG)
            s.run("UNWIND $rows AS r MATCH (l:Leg {id:r.id}), (z:WeatherZone {id:r.zone}) MERGE (l)-[:CROSSES]->(z)",
                  rows=[dict(id=l["id"], zone=l["weather_zone"]) for l in D.LEGS.values()])
            s.run("UNWIND $rows AS r MATCH (l:Leg {id:r.id}), (z:IceZone {id:r.zone}) MERGE (l)-[:CROSSES]->(z)",
                  rows=[dict(id=l["id"], zone=z) for l in D.LEGS.values() for z in l["ice_zones"]])
            s.run("UNWIND $rows AS r MERGE (g:Regulation {id:r.id}) SET g += r", rows=[clean(g) for g in D.REGULATIONS])
            s.run("UNWIND $rows AS r MERGE (t:Technology {id:r.id}) SET t += r", rows=[clean(t) for t in D.TECHNOLOGIES])
            s.run("UNWIND $rows AS r MERGE (p:Person {id:r.id}) SET p += r", rows=D.PERSONS)
            s.run("UNWIND $rows AS r MERGE (w:Warning {id:r.id}) SET w += r", rows=[clean(w) for w in D.WARNINGS])
            s.run("""UNWIND $rows AS r MATCH (w:Warning {id:r.id}) MERGE (v:Vessel {id:r.sender}) SET v.name = r.sender
                     MERGE (w)-[:EMITTED_BY]->(v)""", rows=[dict(id=w["id"], sender=w["sender"]) for w in D.WARNINGS])
            s.run("UNWIND $rows AS r MATCH (w:Warning {id:r.warning}), (z:IceZone {id:r.id}) MERGE (w)-[:LOCATED_IN]->(z)", rows=D.ICE_ZONES)
            s.run("UNWIND $rows AS r MATCH (w:Warning {id:r.m}), (p:Person {id:r.p}) MERGE (w)-[d:DELIVERED_TO]->(p) SET d.t_h = r.t",
                  rows=[dict(m=m, p=p, t=t) for m, p, t in D.DELIVERIES])
            s.run("MATCH (s:Ship {id:'TITANIC'}), (g:Regulation) MERGE (s)-[:SUBJECT_TO]->(g)")
            s.run("MATCH (g:Regulation {id:'REG_COLREG_R6'}), (z:IceZone) MERGE (g)-[:APPLIES_TO]->(z)")
            s.run("MATCH (g:Regulation) WHERE g.id IN ['REG_BOT_1894','REG_SOLAS_1914','REG_SOLAS_1974'] MATCH (s:Ship {id:'TITANIC'}) MERGE (g)-[:APPLIES_TO]->(s)")
            s.run("MERGE (e:Event {id:'TITANIC_SINKING'}) SET e.name='Naufrage du Titanic', e.year=1912 WITH e MATCH (g:Regulation) WHERE g.after_titanic = true MERGE (g)-[:INTRODUCED_AFTER]->(e)")
            for wid, w in D.SCENARIO_WORLDS.items():
                s.run("MERGE (sc:Scenario {id:$id}) SET sc.name=$name", id=wid, name=w["name"])
                s.run("MATCH (sc:Scenario {id:$id}) UNWIND $regs AS g MATCH (r:Regulation {id:g}) MERGE (sc)-[:ENFORCES]->(r)", id=wid, regs=w["regs"])
                s.run("MATCH (sc:Scenario {id:$id}) UNWIND $ts AS t MATCH (x:Technology {id:t}) MERGE (sc)-[:ENABLES]->(x)", id=wid, ts=w["techs"])
            s.run("MATCH (t:Technology), (z:IceZone) WHERE t.id IN ['radar','ice_forecast','radio_priority'] MERGE (t)-[:REDUCES_UNCERTAINTY_ON]->(z)")
            s.run("MATCH (t:Technology), (g:Regulation) WHERE t.reg = g.id MERGE (t)-[:REQUIRED_BY]->(g)")
