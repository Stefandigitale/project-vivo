"""
CERVELLO/STATO_EMOTIVO — Stato emotivo derivato dal vector space.

Alternativa alla simulazione Izhikevich: l'emozione emerge dalla
geometria dello spazio vettoriale, non da neuroni simulati.

Valenza   → media pesata delle valenze dei vettori recenti
Arousal   → velocità di movimento nello spazio (alta velocità = alta arousal)
Umore     → media mobile a lungo termine della valenza

Può essere usato in sostituzione o in parallelo con il cervello simulato.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class StatoEmotivoVettoriale:
    """Stato emotivo derivato dal vector space."""
    valenza: float      # -1..+1
    arousal: float      # 0..1
    umore: float        # -1..+1 (media a lungo termine)
    emozione: str       # etichetta testuale

    def per_prompt(self) -> str:
        parti = []
        if self.valenza > 0.3:
            parti.append(f"umore positivo ({self.valenza:+.2f})")
        elif self.valenza < -0.3:
            parti.append(f"tensione emotiva ({self.valenza:+.2f})")
        if self.arousal > 0.6:
            parti.append("alta attivazione — conversazione intensa")
        elif self.arousal < 0.2:
            parti.append("bassa attivazione — calmo")
        return "; ".join(parti) if parti else ""


def stato_da_spazio(spazio) -> Optional[StatoEmotivoVettoriale]:
    """
    Calcola lo stato emotivo dalla geometria del vector space.

    Args:
        spazio: VectorSpace

    Returns:
        StatoEmotivoVettoriale o None se spazio non disponibile.
    """
    if spazio is None:
        return None

    try:
        valenza = max(-1.0, min(1.0, spazio.valenza_zona()))
        velocita = min(1.0, spazio.velocita())

        # Umore = media a più lungo termine (ultimi 50 punti)
        # Approssimato con la valenza corrente smorzata
        umore = valenza * 0.5

        # Emozione testuale
        if valenza > 0.5:
            emozione = "entusiasta"
        elif valenza > 0.2:
            emozione = "positivo"
        elif valenza < -0.5:
            emozione = "frustrato"
        elif valenza < -0.2:
            emozione = "teso"
        elif velocita > 0.6:
            emozione = "curioso"
        else:
            emozione = "neutro"

        return StatoEmotivoVettoriale(
            valenza=valenza,
            arousal=velocita,
            umore=umore,
            emozione=emozione,
        )
    except Exception:
        return None
