"""VISUALIZZAZIONE/DESCRIZIONI — Converte metriche in linguaggio naturale."""
from __future__ import annotations
from typing import Optional


class GeneratoreDescrizioni:
    """Genera descrizioni testuali delle metriche del vector space."""

    def spazio(self, n_vettori: int, velocita: float, valenza: float) -> str:
        parti = [f"Lo spazio contiene {n_vettori} punti."]
        if velocita > 0.5:
            parti.append("Il modello si sta muovendo rapidamente.")
        elif velocita < 0.1:
            parti.append("Il modello è fermo — argomento stabile.")
        if valenza > 0.3:
            parti.append("La zona è emotivamente positiva.")
        elif valenza < -0.3:
            parti.append("La zona è emotivamente negativa.")
        return " ".join(parti)

    def memoria(self, n_attive: int, n_totale: int, tau_medio: float) -> str:
        if n_totale == 0:
            return "Nessuna memoria registrata."
        perc = int(n_attive / n_totale * 100)
        return (
            f"{n_attive}/{n_totale} memorie attive ({perc}%). "
            f"Durata media: {tau_medio:.0f}h."
        )

    def profilo(self, interessi: list, stile: str) -> str:
        if not interessi:
            return "Profilo in costruzione."
        top = ", ".join(interessi[:3])
        return f"Interessi principali: {top}. Stile: {stile}."

    def modalita(self, modalita: str, motivazione: str) -> str:
        desc = {
            "esplorazione": "Territorio nuovo — molti argomenti diversi.",
            "profondità": "Approfondimento — focus su un tema.",
            "sintesi": "Momento di integrare — molti input accumulati.",
            "cura": "Zona emotiva difficile — tono di supporto.",
            "tecnica": "Contesto tecnico — precisione e codice.",
            "riposo": "Conversazione leggera — tono rilassato.",
            "standard": "Nessuna modalità specifica attiva.",
        }
        testo = desc.get(modalita, modalita)
        if motivazione:
            testo += f" ({motivazione})"
        return testo
