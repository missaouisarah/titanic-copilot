# Copilote de navigation Titanic

> Et si le Titanic avait eu un copilote de navigation moderne ?

Projet de Recherche Opérationnelle, réalisé par Sarah Elmissaoui,
encadré par Ines Abdeljaoued-Tej (2026).

Simulation **contrefactuelle** : on garde le navire et la nuit du 14 avril 1912, mais on lui donne les
connaissances et les outils d'aujourd'hui. Le projet cherche la plus petite intervention qui aurait évité
la collision, et son coût en temps et en carburant.

**Trois piliers**
1. Graphe de connaissances **Neo4j** : routes, tronçons, zones de glace, règlements, flux des messages.
2. **Optimisation robuste** de la route et de la vitesse sous incertitude de glace (OR-Tools CP-SAT, Monte Carlo).
3. **Contrefactuel minimal** et attribution par **valeurs de Shapley**.

**Démo en ligne :** [lien Streamlit à ajouter]

**Transparence sur l'IA :** le code et le poster ont été générés avec l'aide de Claude (Anthropic). Voir
`DECLARATION_IA.md`.

⚠️ Les valeurs marquées « (hyp.) » sont des hypothèses de modélisation, pas des mesures. Les messages de glace
sont reconstitués d'après les enquêtes de 1912.

Tableau de bord d'aide à la décision : graphe de connaissances **Neo4j** + optimisation **OR-Tools (CP-SAT)** + interface **Streamlit**.
Question de recherche : *quelle est la plus petite intervention, parmi celles que permettent nos connaissances actuelles, qui aurait évité la catastrophe, et à quel coût en temps et en carburant ?*

## Lancer le projet

```bash
pip install -r requirements.txt
streamlit run app.py                      # fonctionne tout de suite (copie locale du graphe)

# Avec Neo4j (recommandé pour la soutenance)
docker compose up -d                      # Neo4j sur bolt://localhost:7687  (neo4j / titanic1912)
python -m scripts.load_neo4j              # crée le graphe
streamlit run app.py                      # le badge de la barre latérale passe à « Neo4j connecté »
```
Variables : `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` (voir `.env.example`). Tests : `pytest tests`.

## Correspondance avec le cahier des charges

| Exigence | Où |
|---|---|
| Nœuds Ship, Port, Regulation, WeatherZone, Route, Leg | `src/dataset.py`, `GraphStore.load` |
| Relations DEPARTS_FROM, ARRIVES_AT, CROSSES, SUBJECT_TO, APPLIES_TO | `GraphStore.load` |
| Contraintes d'un navire sur une route, ports compatibles, zones sensibles | requêtes Cypher dans `src/graph_store.py` (`QUERIES`) |
| Optimisation multi-objectif sous contraintes | `src/model.py` : `optimise`, `pareto` |
| Fiche navire, carte, indicateurs, alertes, scénarios comparables | `app.py` (9 onglets) |

Ajouts propres au projet : flux d'information (Warning, Person, DELIVERED_TO), contrefactuel minimal, valeurs de Shapley, curseur temporel.

## Modèles

1. **Risque de glace (Monte Carlo)** : champ d'icebergs gaussien (noyau + glace diffuse des Grands Bancs). Le bord décide sur une *croyance* (80 scénarios, mise à jour par les messages reçus et par la prévision), puis le plan est évalué sur 1 500 champs « vérité terrain » indépendants.
2. **Collision** : P = 1 - exp(-rencontres x P_détection_tardive(v)), avec distance de détection log-normale et distance d'évitement = v x 55 s (hyp.).
3. **Optimisation robuste** : une vitesse par tronçon (CP-SAT), coût = somme pondérée durée / charbon / risque / inconfort, échéance, charbon disponible, plafonds réglementaires de vitesse, et **contrainte probabiliste par scénarios** : P(risque de la route <= seuil) >= confiance.
4. **Pareto** : balayage des poids. **Contrefactuel** : grille déport x vitesse en zone de glace. **Shapley** : 4 technologies, 16 coalitions, chacune réoptimisée.

## Limites du projet

- Heures, positions et libellés des messages de glace : reconstitués, à recouper (enquêtes de 1912, Encyclopedia Titanica).
- Valeurs marquées (hyp.) : soutes, consommation, profondeurs des ports, seuils de confort, temps de réaction, fiabilité du radar, règle des 12 nœuds.
- Les résultats dépendent de ces hypothèses : faire une analyse de sensibilité (onglet Contrefactuel : curseur de risque cible ; barre latérale : visibilité, poids).
- Biais rétrospectif : la position de l'épave ne sert qu'au rejeu de validation, jamais à la décision.
- La route historique est calée pour passer par la position de la collision (c'est un fait historique, pas un résultat).
- Le chemin Neo4j (chargement et requêtes Cypher) n'a pas pu être exécuté contre un serveur réel dans l'environnement de développement ; la copie locale équivalente, elle, est testée. Vérifiez le chargement sur votre machine.
