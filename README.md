# Copilote de navigation Titanic

Tableau de bord d'aide à la décision : graphe de connaissances **Neo4j** + optimisation **OR-Tools (CP-SAT)** + interface **Streamlit**.
Question de recherche : *quelle est la plus petite intervention, parmi celles que permettent nos connaissances actuelles, qui aurait évité la catastrophe, et à quel coût en temps et en carburant ?*

# Lien vers le Dashboard : 
https://titanic-copilot-rdmjgwpaoqgchjtgftxm7d.streamlit.app/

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
| Fiche navire, carte, indicateurs, alertes, scénarios comparables | `app.py` (10 onglets dont « Rejouer la nuit », dessin animé : `src/story.py` + `src/story_template.html`) |

Ajouts propres au projet : flux d'information (Warning, Person, DELIVERED_TO), contrefactuel minimal, valeurs de Shapley, curseur temporel.

## Modèles

1. **Risque de glace (Monte Carlo)** : champ d'icebergs gaussien (noyau + glace diffuse des Grands Bancs). Le bord décide sur une *croyance* (80 scénarios, mise à jour par les messages reçus et par la prévision), puis le plan est évalué sur 1 500 champs « vérité terrain » indépendants.
2. **Collision** : P = 1 - exp(-rencontres x P_détection_tardive(v)), avec distance de détection log-normale et distance d'évitement = v x 55 s (hyp.).
3. **Optimisation robuste** : une vitesse par tronçon (CP-SAT), coût = somme pondérée durée / charbon / risque / inconfort, échéance, charbon disponible, plafonds réglementaires de vitesse, et **contrainte probabiliste par scénarios** : P(risque de la route <= seuil) >= confiance.
4. **Pareto** : balayage des poids. **Contrefactuel** : grille déport x vitesse en zone de glace. **Shapley** : 4 technologies, 16 coalitions, chacune réoptimisée.

## Limites à citer dans le rapport

- Heures, positions et libellés des messages de glace : reconstitués, à recouper (enquêtes de 1912, Encyclopedia Titanica).
- Valeurs marquées (hyp.) : soutes, consommation, profondeurs des ports, seuils de confort, temps de réaction, fiabilité du radar, règle des 12 nœuds.
- Les résultats dépendent de ces hypothèses : faire une analyse de sensibilité (onglet Contrefactuel : curseur de risque cible ; barre latérale : visibilité, poids).
- Biais rétrospectif : la position de l'épave ne sert qu'au rejeu de validation, jamais à la décision.
- La route historique est calée pour passer par la position de la collision (c'est un fait historique, pas un résultat).
- Le chemin Neo4j (chargement et requêtes Cypher) n'a pas pu être exécuté contre un serveur réel dans l'environnement de développement ; la copie locale équivalente, elle, est testée. Vérifiez le chargement sur votre machine.
