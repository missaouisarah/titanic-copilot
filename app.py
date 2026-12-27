"""Copilote de navigation Titanic : tableau de bord d'aide à la décision (Streamlit + Neo4j + OR-Tools)."""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
import streamlit.components.v1 as components
from src import model as M, analysis as A, dataset as D, story as ST
from src.graph_store import GraphStore, QUERIES

CO2_PER_T_COAL = 2.5
INK, SEA, ICE, RED, BRASS, GREEN = "#12263A", "#1F6F8B", "#A9DDEB", "#C8452D", "#B38B3E", "#2E8B6A"
st.set_page_config(page_title="Copilote Titanic", page_icon="🧭", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'Source Serif 4', Georgia, serif !important; letter-spacing: -0.01em; color: #12263A; }
div[data-testid="stMetric"] { background: #fff; border-left: 4px solid #1F6F8B; padding: 10px 14px; border-radius: 4px; }
.pill { display:inline-block; padding:2px 10px; border-radius:12px; font-size:0.82rem; color:#fff; }
.note { border-left:4px solid #B38B3E; background:#fff; padding:8px 14px; font-size:0.92rem; }
</style>""", unsafe_allow_html=True)


@st.cache_resource
def store():
    g = GraphStore(); M.calibrate(g.ship()); return g


g = store(); ship = g.ship(); M.calibrate(ship)
TECH_NAMES = {t["id"]: t["name"] for t in g.technologies()}


def hhmm(h):
    h = h % 24; return f"{int(h):02d} h {int(round((h - int(h)) * 60)):02d}"


# ------------------------------------------------------------------ barre latérale
def apply_world():
    w = st.session_state.world
    if w != "Personnalisé":
        modern = w == "Monde moderne"
        for t in M.TECHS: st.session_state[f"tech_{t}"] = modern
        st.session_state.chance = modern
        st.session_state.profile = "Équilibré" if modern else "Culture de la vitesse (1912)"
        apply_profile()


def apply_profile():
    for k, v in zip(("wT", "wF", "wR", "wC"), A.PROFILES[st.session_state.profile]): st.session_state[k] = v


def defaults():
    st.session_state.setdefault("world", "Monde 1912")
    for t in M.TECHS: st.session_state.setdefault(f"tech_{t}", False)
    st.session_state.setdefault("chance", False); st.session_state.setdefault("profile", "Culture de la vitesse (1912)")
    for k, v in zip(("wT", "wF", "wR", "wC"), A.PROFILES["Culture de la vitesse (1912)"]): st.session_state.setdefault(k, v)


defaults()
with st.sidebar:
    st.markdown("### Copilote Titanic")
    color = GREEN if g.mode == "neo4j" else BRASS
    st.markdown(f"<span class='pill' style='background:{color}'>Graphe : {'Neo4j connecté' if g.mode == 'neo4j' else 'copie locale'}</span>", unsafe_allow_html=True)
    if g.error: st.caption(g.error)
    mode = st.radio("Situation", ["Décision en route (au Corner, 14 avril 17 h 50)", "Planification de la traversée (depuis Queenstown)"])
    START, T_H = ("CORNER", A.CORNER_T_H) if mode.startswith("Décision") else ("QUEENSTOWN", 0.0)
    st.radio("Monde", ["Monde 1912", "Monde moderne", "Personnalisé"], key="world", on_change=apply_world)
    TECHS = tuple(t for t in M.TECHS if st.checkbox(TECH_NAMES[t], key=f"tech_{t}"))
    st.markdown("**Priorités du capitaine**")
    st.selectbox("Profil", list(A.PROFILES), key="profile", on_change=apply_profile)
    sl = [st.slider(lbl, 0.0, 1.0, step=0.01, key=k) for lbl, k in (("Durée", "wT"), ("Carburant", "wF"), ("Sécurité (risque de glace)", "wR"), ("Confort", "wC"))]
    W = tuple(x / (sum(sl) or 1) for x in sl)
    st.markdown("**Contraintes**")
    TOL = st.slider("Retard maximal toléré (h)", 0.0, 12.0, 4.0, 0.5)
    CHANCE = st.checkbox("Contrainte probabiliste (copilote)", key="chance", help="Impose P(risque de la route <= seuil) >= niveau de confiance sur 80 scénarios de glace.")
    EPS = st.slider("Seuil de risque de collision (%)", 0.2, 5.0, 2.0, 0.1) / 100
    CONF = st.slider("Niveau de confiance (%)", 50, 99, 90) / 100
    COAL = st.number_input("Charbon disponible (t)", 1000, 6000, 3000 if START == "CORNER" else 5600, 100)
    VIS_LBL = st.selectbox("Visibilité", ["Nuit noire, mer calme (14 avril 1912)", "Jour clair"],
                           help="Agit sur la distance de détection des icebergs, donc sur le RISQUE affiché. Le plan (vitesses, route) ne change que si le risque pèse assez dans le choix.")
    VIS = M.VIS_NIGHT if VIS_LBL.startswith("Nuit") else M.VIS_DAY
    UKC = st.slider("Marge sous quille (m)", 0.0, 3.0, 1.0, 0.1)

WORLD_REGS = g.regulations("1912") + [r for r in g.regulations("MODERN") if any(t in TECHS for t, reg in [(x["id"], x["reg"]) for x in g.technologies()] if reg == r["id"])]


@st.cache_data(show_spinner="Optimisation en cours…")
def cached_run(_g, start, techs, w, t_h, tol, eps, conf, coal, vis, chance, ukc):
    return A.run(_g, start, techs, w, t_h, tol, eps, conf, coal, vis, chance, ukc)


@st.cache_data(show_spinner=False)
def cached_hist(_g, start, techs, vis, ukc):
    return A.historical(_g, start, techs, vis, ukc)


@st.cache_data(show_spinner="Calcul du front de Pareto…")
def cached_pareto(_g, start, techs, t_h, tol, coal, vis, ukc):
    cands = A.candidates(_g, start, techs, ukc)
    return M.pareto(cands, techs, M.known_warnings(_g.warnings(), t_h, techs), tol, coal, 7, vis)


@st.cache_data(show_spinner="Calcul des valeurs de Shapley (16 coalitions)…")
def cached_shapley(_g, w, tol, coal, vis, ukc):
    return A.shapley_risk(_g, w, tol, coal, vis, "CORNER", A.CORNER_T_H, ukc)


@st.cache_data(show_spinner=False)
def cached_timeline(_g, techs):
    hrs = np.arange(8, 23.76, 0.5); return hrs, A.alert_timeline(_g, techs, hrs)


@st.cache_data(show_spinner="Préparation du dessin…")
def cached_story(_g, tol, eps, conf, vis, ukc):
    return ST.render_html(ST.build_story(_g, tol, eps, conf, 3000, vis, ukc))


res = cached_run(g, START, TECHS, W, T_H, TOL, EPS, CONF, COAL, VIS, CHANCE, UKC)
hist_plan, hist_cand = cached_hist(g, START, TECHS, VIS, UKC)
best = res["best"]

st.title("Et si le Titanic avait eu un copilote moderne ?")
st.caption("Simulation rétrospective : le système ne prétend pas avoir existé en 1912. Les paramètres marqués (hyp.) sont des hypothèses de modélisation.")
def delta(a, b, unit="", pct=False):
    return f"{a - b:+.1f}{unit}"


# Bandeau de résultats : visible quel que soit l'onglet, se met à jour à chaque changement de paramètre
if best:
    b_ = st.columns(6)
    b_[0].metric("Route retenue", best["route"])
    b_[1].metric("Durée du plan", f"{best['hours']:.1f} h", delta(best["hours"], hist_plan["hours"], " h vs historique"), delta_color="inverse")
    b_[2].metric("Charbon du plan", f"{best['coal_t']:.0f} t", delta(best["coal_t"], hist_plan["coal_t"], " t"), delta_color="inverse")
    b_[3].metric("Risque du plan", f"{best['risk_mean'] * 100:.2f} %", f"{(best['risk_mean'] - hist_plan['risk_mean']) * 100:+.2f} pt vs historique", delta_color="inverse")
    b_[4].metric("Vitesse moyenne", f"{np.mean(best['speeds']):.1f} nœuds")
    b_[5].metric("CO₂ émis (hyp.)", f"{best['coal_t'] * CO2_PER_T_COAL:,.0f} t".replace(",", " "), delta((best["coal_t"] - hist_plan["coal_t"]) * CO2_PER_T_COAL, 0, " t"), delta_color="inverse",
                 help="Estimation : environ 2,5 t de CO₂ par tonne de charbon brûlé (hypothèse à justifier).")
else:
    st.error("Aucun plan ne respecte toutes les contraintes : augmentez le retard toléré, relâchez le seuil de risque ou désactivez la contrainte probabiliste.")
if best:
    deadline_h = hist_plan["hours"] + TOL
    if best["hours"] >= deadline_h - 0.15:
        st.info(f"Échéance atteinte : le plan utilise tout le retard toléré (+{TOL:g} h). Il ne peut plus ralentir. Augmentez « Retard maximal toléré » pour économiser du charbon.")
    elif np.mean(best["speeds"]) >= 22.5:
        st.info("Ce profil privilégie la vitesse maximale (23 nœuds). Augmentez le poids Carburant ou Sécurité, ou choisissez le profil Économique, pour voir la durée et le charbon bouger.")
st.caption("Les paramètres de la barre latérale agissent sur ce bandeau et sur les onglets Carte, Recommandation, Scénarios, Conformité. L'onglet Navire et ports est une fiche fixe. Le premier calcul d'une combinaison peut prendre quelques secondes.")
tabs = st.tabs(["Rejouer la nuit", "Navire et ports", "Carte et routes", "Recommandation", "Scénarios et Pareto", "Flux d'information",
                "Curseur temporel", "Contrefactuel et Shapley", "Conformité et alertes", "Graphe Neo4j"])


story_tab, tabs = tabs[0], tabs[1:]
with story_tab:
    st.markdown("**Le 14 avril 1912, rejouée avec deux équipements.** Lancez la lecture : les messages de glace voyagent jusqu'au navire, la croyance du bord (zone colorée) évolue, et les deux Titanic suivent leur route.")
    html_ = cached_story(g, TOL, EPS, CONF, VIS, UKC)          # HTML généré par notre code (données du projet uniquement)
    if hasattr(st, "iframe"): st.iframe(html_, height=880)       # Streamlit récent
    else: components.html(html_, height=880, scrolling=False)    # versions plus anciennes
    st.caption("Dessin généré à partir du graphe (routes, tronçons, zones de glace, messages) et du solveur (plan du copilote). Position de l'iceberg fatal : validation uniquement. Glace réelle : un tirage aléatoire, invisible pour le bord.")


def route_xy(c):
    return [c["legs"][0]["lat_a"]] + [l["lat_b"] for l in c["legs"]], [c["legs"][0]["lon_a"]] + [l["lon_b"] for l in c["legs"]]


# ------------------------------------------------------------------ 1. Navire et ports
with tabs[0]:
    st.subheader(ship["name"])
    c = st.columns(4)
    c[0].metric("Longueur / largeur", f"{ship['length_m']} m / {ship['beam_m']} m"); c[1].metric("Tirant d'eau", f"{ship['draft_m']} m")
    c[2].metric("Déplacement", f"{ship['displacement_t']:,} t".replace(",", " ")); c[3].metric("Vitesse max / service", f"{ship['max_speed_kn']:.0f} / {ship['service_speed_kn']:.0f} nœuds")
    c = st.columns(4)
    c[0].metric("Soutes (hyp.)", f"{ship['coal_bunker_t']} t"); c[1].metric("Charbon à 21 nœuds (hyp.)", f"{ship['coal_t_per_day_service']} t/jour")
    c[2].metric("Personnes à bord", ship["persons_on_board"]); c[3].metric("Canots", f"{ship['lifeboats']} ({ship['lifeboat_cap']} places)")
    cp = g.comfort_profile()
    st.markdown(f"**Seuils de confort (hyp.)** : houle Hs <= {cp['max_hs_m']} m, roulis <= {cp['max_roll_deg']}°, mal de mer <= {cp['max_msi_pct']} %.")
    st.markdown("**Loi de consommation calibrée** : charbon (t/h) = k · v³ avec k = %.5f, soit %.1f t/h à 22,5 nœuds." % (M.K_FUEL, M.K_FUEL * 22.5 ** 3))
    st.markdown("#### Ports compatibles avec le tirant d'eau")
    pdf = pd.DataFrame(g.ports(UKC))
    pdf["Compatible"] = pdf["draft_ok"].map({True: "oui", False: "non"}); pdf["Accès"] = pdf["anchorage_only"].map({True: "mouillage (tenders)", False: "à quai"})
    st.dataframe(pdf[["name", "country", "max_draft_m", "Accès", "Compatible"]].rename(columns={"name": "Port", "country": "Pays", "max_draft_m": "Profondeur max (m)"}), hide_index=True, width="stretch")
    with st.expander("Requête Cypher utilisée"): st.code(QUERIES["ports_compatibles"], language="cypher")

# ------------------------------------------------------------------ 2. Carte
with tabs[1]:
    zoom = st.toggle("Zoom sur les Grands Bancs", value=START == "CORNER")
    fig = go.Figure()
    full = g.candidate_routes("QUEENSTOWN", UKC, [])
    for c_ in full + [x for x in res["candidates"] if x["route_id"].startswith("DET")]:
        la, lo = route_xy(c_); fig.add_trace(go.Scattergeo(lat=la, lon=lo, mode="lines", line=dict(width=1.2, color="#9AA9B8"), name=c_["route_name"], hoverinfo="name"))
    for z in D.ICE_ZONES:
        fig.add_trace(go.Scattergeo(lat=[z["lat_min"], z["lat_min"], z["lat_max"], z["lat_max"], z["lat_min"]], lon=[z["lon_min"], z["lon_max"], z["lon_max"], z["lon_min"], z["lon_min"]],
                                    mode="lines", fill="toself", fillcolor="rgba(169,221,235,0.25)", line=dict(width=1, color=SEA), name=z["id"], hoverinfo="name", showlegend=False))
    if best:
        for l, v in zip(best["legs"], best["speeds"]):
            fig.add_trace(go.Scattergeo(lat=[l["lat_a"], l["lat_b"]], lon=[l["lon_a"], l["lon_b"]], mode="lines", line=dict(width=4, color=RED if v <= 18 else (BRASS if v <= 21 else INK)),
                                        hovertext=f"{v:g} nœuds", hoverinfo="text", showlegend=False))
    W_ = g.warnings()
    fig.add_trace(go.Scattergeo(lat=[w["lat"] for w in W_], lon=[w["lon"] for w in W_], mode="markers+text", textposition="top right", text=[w["sender"] for w in W_],
                                marker=dict(size=10, symbol="diamond", color=[GREEN if w["delivered_1912"] else RED for w in W_]), name="Avertissements (vert = livré en 1912, rouge = perdu)"))
    fig.add_trace(go.Scattergeo(lat=[A.BERG[0]], lon=[A.BERG[1]], mode="markers", marker=dict(size=13, symbol="x", color=RED), name="Position de l'épave (validation)"))
    pts = g.ports(UKC); fig.add_trace(go.Scattergeo(lat=[p["lat"] for p in pts], lon=[p["lon"] for p in pts], mode="markers+text", text=[p["name"].split(" (")[0] for p in pts], textposition="bottom center", marker=dict(size=7, color=INK), name="Ports"))
    rng = dict(lataxis_range=[37, 46], lonaxis_range=[-60, -40]) if zoom else dict(lataxis_range=[36, 54], lonaxis_range=[-78, -5])
    fig.update_geos(projection_type="mercator", showland=True, landcolor="#E8E4DA", showocean=True, oceancolor="#DCEBF2", showcoastlines=True, coastlinecolor="#7A8B99", **rng)
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=-0.05))
    st.plotly_chart(fig, width="stretch")
    st.caption("Trait épais : plan recommandé (rouge <= 18 nœuds, ocre <= 21 nœuds, bleu nuit au-delà). Rectangles : zones de glace issues des avertissements.")
    st.markdown("#### Zones météorologiques (climatologie d'avril, hyp.)")
    st.dataframe(pd.DataFrame(g.weather_zones()).rename(columns={"name": "Zone", "avg_hs_m": "Hs moyenne (m)", "fog_prob": "Brouillard", "wind_kn": "Vent (nœuds)", "sea_temp_c": "Mer (°C)"}).drop(columns="id"), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 3. Recommandation
with tabs[2]:
    if not best:
        st.error("Aucun plan ne respecte toutes les contraintes. Augmentez le retard toléré, relâchez le seuil de risque, ou désactivez la contrainte probabiliste.")
    else:
        st.subheader(f"Recommandation : {best['name']}")
        k = st.columns(5)
        k[0].metric("Durée restante", f"{best['hours']:.1f} h", delta(best["hours"], hist_plan["hours"], " h vs historique"), delta_color="inverse")
        k[1].metric("Charbon", f"{best['coal_t']:.0f} t", delta(best["coal_t"], hist_plan["coal_t"], " t"), delta_color="inverse")
        k[2].metric("Risque de collision moyen", f"{best['risk_mean'] * 100:.2f} %", f"{(best['risk_mean'] - hist_plan['risk_mean']) * 100:+.2f} pt", delta_color="inverse")
        k[3].metric("Risque P95", f"{best['risk_p95'] * 100:.2f} %")
        k[4].metric("Indice d'inconfort", f"{best['comfort']:.0f}", f"{best['comfort'] - hist_plan['comfort']:+.0f}", delta_color="inverse")
        ice_ids = {"ICE_" + w["id"][2:] for w in res["known"]}
        fig = go.Figure()
        labels = [f"{l['a'].replace('_', ' ')}" for l in best["legs"]]
        in_ice = [bool(set(l["ice_zones"]) & ice_ids) for l in best["legs"]]
        fig.add_bar(x=labels, y=best["speeds"], marker_color=[RED if i else SEA for i in in_ice], name="Vitesse recommandée")
        fig.add_scatter(x=labels, y=[M.HIST_SPEED] * len(labels), mode="lines", line=dict(color=BRASS, dash="dash"), name="Historique (22,5 nœuds)")
        fig.update_layout(height=340, yaxis_title="nœuds", yaxis_range=[8, 24], margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Barres rouges : tronçons traversant une zone de glace connue du pont à l'heure de la décision.")
        st.markdown(f"Avertissements connus du pont à {hhmm(T_H)} : " + (", ".join(w["sender"] for w in res["known"]) or "aucun") + ".")
        rows = [dict(Route=p["name"], Faisable="oui" if p["feasible"] else "non", **({"Durée (h)": round(p["hours"], 1), "Charbon (t)": round(p["coal_t"]), "Risque moyen (%)": round(p["risk_mean"] * 100, 2), "Risque P95 (%)": round(p["risk_p95"] * 100, 2), "Score": round(p["_score"], 3)} if p["feasible"] else {})) for p in res["plans"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Le risque est évalué sur 1 500 champs de glace « vérité terrain » distincts des 80 scénarios de croyance utilisés pour décider.")

# ------------------------------------------------------------------ 4. Scénarios et Pareto
SCEN = [("1. Historique (22,5 nœuds)", (), None, False), ("2. Économique 1912", (), "Économique", False), ("3. Prudent 1912 (mêmes informations)", (), "Prudent", False),
        ("4. Moderne complet, équilibré", M.TECHS, "Équilibré", True), ("5. Moderne complet, économique", M.TECHS, "Économique", True)]
with tabs[3]:
    rows = []
    for name, tc, prof, ch in SCEN:
        if prof is None:
            hp, _ = cached_hist(g, START, tc, VIS, UKC); p = hp
        else:
            r = cached_run(g, START, tuple(tc), A.PROFILES[prof], T_H, TOL, EPS, CONF, COAL, VIS, ch, UKC); p = r["best"]
        if p: rows.append({"Scénario": name, "Route": p["route"], "Durée (h)": p["hours"], "Charbon (t)": p["coal_t"], "Risque moyen (%)": p["risk_mean"] * 100, "Risque P95 (%)": p["risk_p95"] * 100, "Inconfort": p["comfort"]})
        else: rows.append({"Scénario": name, "Route": "infaisable"})
    sdf = pd.DataFrame(rows); st.dataframe(sdf.round(2), hide_index=True, width="stretch")
    ok = sdf.dropna(subset=["Durée (h)"])
    fig = go.Figure(go.Bar(x=ok["Scénario"], y=ok["Risque moyen (%)"], marker_color=[RED if r > 3 else (BRASS if r > 1 else GREEN) for r in ok["Risque moyen (%)"]], text=ok["Risque moyen (%)"].round(2), textposition="outside"))
    fig.update_layout(height=300, yaxis_title="Risque de collision moyen (%)", margin=dict(l=0, r=0, t=10, b=0)); st.plotly_chart(fig, width="stretch")
    st.markdown("#### Front de Pareto (durée, charbon, risque)")
    if st.button("Calculer le front de Pareto avec le monde sélectionné"):
        st.session_state["pareto"] = cached_pareto(g, START, TECHS, T_H, TOL, COAL, VIS, UKC)
    if "pareto" in st.session_state:
        P = pd.DataFrame(st.session_state["pareto"])
        fig = go.Figure(go.Scatter(x=P["hours"], y=P["risk"] * 100, mode="markers", marker=dict(size=14, color=P["coal_t"], colorscale="Blues", showscale=True, colorbar=dict(title="Charbon (t)")),
                                   text=P["route"], hovertemplate="%{text}<br>%{x:.1f} h<br>%{y:.2f} % de risque"))
        fig.update_layout(height=380, xaxis_title="Durée (h)", yaxis_title="Risque moyen (%)", margin=dict(l=0, r=0, t=10, b=0)); st.plotly_chart(fig, width="stretch")
        st.caption("Chaque point est non dominé : gagner sur un critère coûte sur un autre (méthode des sommes pondérées sur 34 jeux de poids).")

# ------------------------------------------------------------------ 5. Flux d'information
with tabs[4]:
    W_ = g.warnings(); modern_flow = st.toggle("Afficher ce que donnerait la veille radio prioritaire", value=False)
    names = [w["sender"] for w in W_] + ["Opérateurs radio", "Officier de quart", "Capitaine", "Armateur", "Jamais transmis"]
    idx = {n: i for i, n in enumerate(names)}; pid = {"RADIO": "Opérateurs radio", "BRIDGE": "Officier de quart", "SMITH": "Capitaine", "ISMAY": "Armateur"}
    src, tgt, col = [], [], []
    for w in W_:
        chain = [pid[p["person"]] for p in w["path"]]
        seq = [w["sender"]] + chain
        if not w["t_captain_h"]: seq = seq + (["Capitaine"] if modern_flow else ["Jamais transmis"])
        for a, b in zip(seq[:-1], seq[1:]):
            src.append(idx[a]); tgt.append(idx[b])
            col.append("rgba(200,69,45,0.55)" if b == "Jamais transmis" else ("rgba(46,139,106,0.55)" if (modern_flow and not w["t_captain_h"]) else "rgba(31,111,139,0.5)"))
    fig = go.Figure(go.Sankey(node=dict(label=names, pad=18, color=[SEA] * len(W_) + [INK, INK, BRASS, INK, RED]), link=dict(source=src, target=tgt, value=[1] * len(src), color=col)))
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0)); st.plotly_chart(fig, width="stretch")
    tab = pd.DataFrame([{"Message": w["sender"], "Reçu à bord": hhmm(w["t_recv_h"]), "Chez le capitaine": hhmm(w["t_captain_h"]) if w["t_captain_h"] else "jamais",
                         "Délai (min)": round((w["t_captain_h"] - w["t_recv_h"]) * 60) if w["t_captain_h"] else None, "Contenu": w["text"]} for w in W_])
    st.dataframe(tab, hide_index=True, width="stretch")
    lost = [w for w in W_ if not w["t_captain_h"]]
    st.markdown(f"<div class='note'>{len(lost)} avertissements sur {len(W_)} n'ont jamais atteint le capitaine. Heures et libellés reconstitués, à recouper avec les enquêtes de 1912.</div>", unsafe_allow_html=True)
    with st.expander("Requêtes Cypher"):
        st.code(QUERIES["flux_information"], language="cypher"); st.code(QUERIES["messages_perdus"], language="cypher")

# ------------------------------------------------------------------ 6. Curseur temporel
with tabs[5]:
    h = st.slider("Heure le 14 avril", 8.0, 23.67, A.CORNER_T_H, 0.25, format="%.2f")
    st.markdown(f"**{hhmm(h)}**")
    hrs, tl_old = cached_timeline(g, ()); _, tl_new = cached_timeline(g, tuple(M.TECHS))
    cur_old, cur_new = A.alert_level(g, (), h, visibility=VIS), A.alert_level(g, tuple(M.TECHS), h, visibility=VIS)
    lat, lon, _ = A.ship_position(g, h)
    c = st.columns(4)
    c[0].metric("Position", f"{lat:.2f}°N {abs(lon):.2f}°W"); c[1].metric("Messages connus (1912)", len(cur_old["known"]))
    c[2].metric("Messages connus (moderne)", len(cur_new["known"])); c[3].metric("Risque 200 nm (1912 → moderne)", f"{cur_old['collision'] * 100:.1f} % → {cur_new['collision'] * 100:.1f} %")
    fig = go.Figure()
    fig.add_scatter(x=hrs, y=[t["collision"] * 100 for t in tl_old], name="Risque de collision, équipement 1912", line=dict(color=RED, width=3))
    fig.add_scatter(x=hrs, y=[t["collision"] * 100 for t in tl_new], name="Risque de collision, équipement moderne", line=dict(color=GREEN, width=3))
    fig.add_scatter(x=hrs, y=[t["exposure"] * 100 for t in tl_new], name="Exposition à la glace connue (moderne)", line=dict(color=SEA, dash="dot"))
    fig.add_vline(x=h, line_color=INK); fig.add_vline(x=23.67, line_color=RED, line_dash="dash", annotation_text="collision 23 h 40")
    fig.update_layout(height=360, xaxis_title="Heure (14 avril)", yaxis_title="% sur les 200 prochains milles à 22,5 nœuds", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.25)); st.plotly_chart(fig, width="stretch")
    st.markdown("Messages connus du pont à cette heure (monde 1912) : " + (", ".join(w["sender"] for w in cur_old["known"]) or "aucun"))
    st.markdown("Messages connus avec veille prioritaire : " + (", ".join(w["sender"] for w in cur_new["known"]) or "aucun"))

# ------------------------------------------------------------------ 7. Contrefactuel et Shapley
with tabs[6]:
    st.subheader("Rejeu de la nuit du 14 avril")
    cands_c = A.candidates(g, "CORNER", ())
    hist_c = next(c_ for c_ in cands_c if c_["route_id"] == "SOUTH")
    hp_c, _ = cached_hist(g, "CORNER", (), VIS, UKC)
    rp = M.replay(hist_c, hp_c["vidx"], A.BERG, (), VIS)
    vc = M.v_crit(VIS, ())
    c = st.columns(3)
    if rp:
        c[0].metric("Probabilité de détection tardive à 22,5 nœuds", f"{rp[0]['p_hit'] * 100:.0f} %"); c[1].metric("Vitesse critique (détection médiane)", f"{vc:.1f} nœuds")
        ice_legs = [l for l in hist_c["legs"] if -53 <= l["lon_b"] <= -46]
        vlow = float(M.SPEEDS[M.SPEEDS <= vc].max()); dt = sum(l["distance_nm"] for l in ice_legs) * (1 / vlow - 1 / M.HIST_SPEED)
        c[2].metric(f"Coût de ralentir à {vlow:g} nœuds sur {sum(l['distance_nm'] for l in ice_legs):.0f} nm", f"+{dt:.1f} h")
    st.markdown(f"<div class='note'>La position de l'épave sert uniquement à valider. Le modèle de décision ne la connaît pas : il raisonne sur un champ de glace aléatoire, mis à jour par les messages reçus. Hypothèses : réaction et giration {M.T_REACT_S:.0f} s, détection médiane {VIS:.2f} nm.</div>", unsafe_allow_html=True)
    st.subheader("Contrefactuel minimal")
    eps_cf = st.slider("Risque cible (%)", 1.0, 6.0, 3.0, 0.5, key="eps_cf") / 100
    df = pd.DataFrame(M.counterfactual_grid(cands_c, hist_c, (), eps_cf, 7, VIS))
    df["Type"] = np.where((df.detour_nm == 0) & (df.v_ice < M.HIST_SPEED), "Ralentir", np.where((df.detour_nm > 0) & (df.v_ice == M.HIST_SPEED), "Dévier", np.where(df.detour_nm + (M.HIST_SPEED - df.v_ice) == 0, "Historique", "Combiner")))
    safe = df[df.safe].sort_values("delay_h")
    if safe.empty: st.warning("Aucune intervention de la grille n'atteint ce risque avec l'équipement de 1912. Relevez la cible ou testez avec le radar.")
    else:
        b = safe.iloc[0]; st.success(f"Intervention la moins coûteuse : déport de {b.detour_nm:.0f} nm et {b.v_ice:g} nœuds en zone de glace, soit +{b.delay_h:.1f} h et {b.extra_coal_t:+.0f} t de charbon, pour un risque de {b.risk * 100:.1f} %.")
        show = safe.groupby("Type").head(1)[["Type", "detour_nm", "v_ice", "delay_h", "extra_coal_t", "risk"]]
        st.dataframe(show.rename(columns={"detour_nm": "Déport (nm)", "v_ice": "Vitesse en zone (nœuds)", "delay_h": "Retard (h)", "extra_coal_t": "Charbon en plus (t)", "risk": "Risque"}).round(3), hide_index=True, width="stretch")
    fig = go.Figure()
    for t_, c_ in (("Ralentir", BRASS), ("Dévier", SEA), ("Combiner", "#8A97A6"), ("Historique", RED)):
        d_ = df[df.Type == t_]; fig.add_scatter(x=d_.delay_h, y=d_.risk * 100, mode="markers", name=t_, marker=dict(color=c_, size=9))
    fig.add_hline(y=eps_cf * 100, line_dash="dash", line_color=INK); fig.update_layout(height=320, xaxis_title="Retard (h)", yaxis_title="Risque moyen (%)", margin=dict(l=0, r=0, t=10, b=0)); st.plotly_chart(fig, width="stretch")
    st.subheader("Attribution par technologie (valeurs de Shapley)")
    prof_s = st.selectbox("Décideur", list(A.PROFILES), index=0, key="shap_prof")
    if st.button("Calculer les valeurs de Shapley"):
        st.session_state["shap"] = (prof_s, cached_shapley(g, A.PROFILES[prof_s], TOL, 3000, VIS, UKC))
    if "shap" in st.session_state:
        ps, (phi, cache, r0) = st.session_state["shap"]
        fig = go.Figure(go.Bar(y=[TECH_NAMES[t] for t in phi], x=[v * 100 for v in phi.values()], orientation="h", marker_color=SEA, text=[f"{v * 100:.2f} pt" for v in phi.values()]))
        fig.update_layout(height=260, xaxis_title="Réduction du risque de collision (points de %)", margin=dict(l=0, r=0, t=10, b=0)); st.plotly_chart(fig, width="stretch")
        st.caption(f"Décideur : {ps}. Risque sans aucune technologie : {r0 * 100:.2f} %. La somme des contributions égale le gain de la coalition complète ({sum(phi.values()) * 100:.2f} pt).")

# ------------------------------------------------------------------ 8. Conformité et alertes
with tabs[7]:
    ice_known = {"ICE_" + w["id"][2:] for w in res["known"]}
    cr = A.compliance(ship, WORLD_REGS, TECHS, best["speeds"] if best else None, best["legs"] if best else None, ice_known)
    st.subheader("Vérification de conformité")
    st.dataframe(pd.DataFrame([{"Règle": a, "Statut": "conforme" if ok_ else "non conforme", "Détail": d_} for a, ok_, d_ in cr]), hide_index=True, width="stretch")
    st.subheader("Alertes")
    for z in g.weather_zones():
        if z["fog_prob"] >= 0.3: st.warning(f"{z['name']} : brouillard fréquent ({z['fog_prob']:.0%}), détection visuelle réduite.")
        if z["sea_temp_c"] <= 2: st.error(f"{z['name']} : eau à {z['sea_temp_c']} °C, survie très courte en cas d'évacuation.")
        if z["avg_hs_m"] > cp["max_hs_m"]: st.warning(f"{z['name']} : houle moyenne au-dessus du seuil de confort.")
    for w in res["known"]: st.info(f"Glace signalée par {w['sender']} à {hhmm(w['t_recv_h'])} : {w['text']}")
    for r in g.regulations("MODERN"): st.caption(f"Règle moderne : {r['name']} ({r['year']})")

# ------------------------------------------------------------------ 9. Graphe Neo4j
with tabs[8]:
    st.subheader("Graphe de connaissances")
    st.dataframe(pd.DataFrame(g.stats()), hide_index=True, width="content")
    st.markdown("Les données d'optimisation proviennent de ces requêtes Cypher :")
    for k_, q_ in QUERIES.items():
        with st.expander(k_): st.code(q_, language="cypher")
    if g.mode == "neo4j":
        q = st.text_area("Console Cypher", "MATCH (r:Route)-[:HAS_LEG]->(l:Leg) RETURN r.name AS route, count(l) AS tronçons")
        if st.button("Exécuter"): st.dataframe(pd.DataFrame(g.run_cypher(q)))
    else:
        st.info("Neo4j non connecté : les requêtes ci-dessus sont exécutées sur une copie locale équivalente. Lancez `docker compose up -d` puis `python -m scripts.load_neo4j`.")
