"""Charge le graphe de connaissances dans Neo4j.  Usage :  python -m scripts.load_neo4j"""
import os
from neo4j import GraphDatabase
from src.graph_store import GraphStore

if __name__ == "__main__":
    uri, user, pwd = os.getenv("NEO4J_URI", "bolt://localhost:7687"), os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "titanic1912")
    drv = GraphDatabase.driver(uri, auth=(user, pwd))
    drv.verify_connectivity()
    GraphStore.load(GraphStore.__new__(GraphStore), drv)
    with drv.session() as s:
        for r in s.run("MATCH (n) UNWIND labels(n) AS l RETURN l, count(*) AS n ORDER BY n DESC"):
            print(f"{r['l']:<16}{r['n']}")
    print("Graphe chargé.")
