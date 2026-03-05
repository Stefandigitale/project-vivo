"""
PROFILO — Modellazione relazionale dell'utente.

Moduli:
  grafo       → GrafoProfilo: rete di concetti e relazioni
  pattern     → AnalistaPattern: stile comunicativo e abitudini
  evoluzione  → EvoluzioneProfilo: snapshot e tendenze nel tempo
"""

from terminale_vivo.profilo.grafo import GrafoProfilo
from terminale_vivo.profilo.pattern import AnalistaPattern, PatternComunicativo
from terminale_vivo.profilo.evoluzione import EvoluzioneProfilo, SnapshotProfilo, DeltaProfilo

__all__ = [
    "GrafoProfilo",
    "AnalistaPattern",
    "PatternComunicativo",
    "EvoluzioneProfilo",
    "SnapshotProfilo",
    "DeltaProfilo",
]
