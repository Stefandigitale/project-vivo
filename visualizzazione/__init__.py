"""
VISUALIZZAZIONE — Grafici e dashboard per Terminale Vivo.

Ogni metrica del vector space ha una visualizzazione associata
con descrizione in linguaggio naturale.

Moduli:
  grafici/    → Widget grafici ASCII per ogni dimensione del sistema
  dashboard   → Dashboard completa con tutte le visualizzazioni
  descrizioni → Genera descrizioni testuali delle metriche
"""

from terminale_vivo.visualizzazione.descrizioni import GeneratoreDescrizioni
from terminale_vivo.visualizzazione.dashboard import Dashboard

__all__ = [
    "GeneratoreDescrizioni",
    "Dashboard",
]
