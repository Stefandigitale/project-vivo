"""
COGNIZIONE — Il loop cognitivo di Terminale Vivo.

Questo package orchestra l'intera pipeline di elaborazione:
  input → embedding → posizione → contesto → generazione → salvataggio → aggiornamento profilo

Moduli:
  contesto    → AssemblatoreContesto: costruisce il contesto per la generazione
  stato       → StatoCognitivo: stato derivato dalla geometria vettoriale
  loop        → LoopCognitivo: pipeline completa model-agnostica
"""

from terminale_vivo.cognizione.contesto import AssemblatoreContesto, ContestoAssemblato
from terminale_vivo.cognizione.stato import StatoCognitivo
from terminale_vivo.cognizione.loop import LoopCognitivo

__all__ = [
    "AssemblatoreContesto",
    "ContestoAssemblato",
    "StatoCognitivo",
    "LoopCognitivo",
]
