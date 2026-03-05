"""
MEMORIA — Sistema di memoria semantica per Terminale Vivo.

Sostituisce la semplice ricerca per keyword con un sistema
di recupero basato su prossimità vettoriale, decadimento temporale
e associazioni apprese.

Moduli:
  traccia       → TracciaMemoria: oggetto vettoriale con decadimento
  recupero      → RecuperatoreSemantico: retrieval contestuale
  consolidamento → ConsolidatoreMemoria: episodico → semantico
  associazioni  → ReteAssociativa: spreading activation
"""

from terminale_vivo.memoria.traccia import TracciaMemoria, crea_traccia
from terminale_vivo.memoria.recupero import RecuperatoreSemantico, RicordoRecuperato
from terminale_vivo.memoria.consolidamento import ConsolidatoreMemoria
from terminale_vivo.memoria.associazioni import ReteAssociativa

__all__ = [
    "TracciaMemoria",
    "crea_traccia",
    "RecuperatoreSemantico",
    "RicordoRecuperato",
    "ConsolidatoreMemoria",
    "ReteAssociativa",
]
