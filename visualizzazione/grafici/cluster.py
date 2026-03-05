"""
GRAFICI/CLUSTER — Mappa dei cluster semantici.

Visualizza i cluster semantici del vector space:
ogni cluster è un gruppo di concetti correlati.

Il grafico mostra:
  - Nome/etichetta del cluster (dalle parole più frequenti nei testi)
  - Dimensione (numero di punti)
  - Barra proporzionale alla dimensione
  - Coesione (quanto i punti sono vicini tra loro)
  - La posizione corrente del modello in quale cluster si trova

La descrizione interpreta la struttura cognitiva:
  - Quante zone tematiche distinte ci sono?
  - Qual è la zona dominante?
  - I cluster sono coesi o dispersi?
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from rich.table import Table
from rich.text import Text
from rich.console import RenderableType

from terminale_vivo.visualizzazione.grafici.base import (
    GraficoBase, COLORE_POSITIVO, COLORE_NEUTRO,
    COLORE_NEUTRO_GRIGIO,
)

MAX_CLUSTER_VISUALIZZATI = 10
COLORI_CLUSTER = [
    "cyan", "green", "yellow", "magenta", "blue",
    "red", "bold cyan", "bold green", "bold yellow", "bold magenta",
]


class GraficoCluster(GraficoBase):
    """
    Mappa dei cluster semantici.

    Uso:
        grafico = GraficoCluster(
            cluster_engine=cluster_engine,
            spazio=spazio,
        )
        console.print(grafico.render_con_descrizione())
    """

    def __init__(self, cluster_engine=None, spazio=None):
        self._cluster = cluster_engine
        self._spazio = spazio

    @property
    def titolo(self) -> str:
        return "Cluster Semantici — Mappa Tematica"

    def render(self) -> RenderableType:
        dati = self._estrai_dati_cluster()

        if not dati:
            return Text("  [cluster non ancora calcolati]", style="dim")

        cluster_attivo = self._cluster_corrente()

        tabella = Table(
            show_header=True,
            header_style="dim cyan",
            border_style="dim",
            expand=False,
        )
        tabella.add_column("#", width=3, justify="right")
        tabella.add_column("Tema", max_width=24)
        tabella.add_column("Dimensione", width=20)
        tabella.add_column("Coesione", width=8, justify="right")
        tabella.add_column("", width=3)  # marker posizione

        for idx, (n_punti, temi, coesione, label) in enumerate(dati[:MAX_CLUSTER_VISUALIZZATI]):
            colore = COLORI_CLUSTER[idx % len(COLORI_CLUSTER)]
            n_max = max(d[0] for d in dati) if dati else 1
            barra = self._barra(n_punti / n_max, larghezza=14)
            coesione_str = f"{coesione:.2f}"

            # Marker se è il cluster corrente
            marker = "◄" if idx == cluster_attivo else ""

            tabella.add_row(
                f"[{colore}]{idx}[/]",
                f"[{colore}]{label[:23]}[/]",
                f"[{colore}]{barra}[/] {n_punti}",
                coesione_str,
                f"[bold white]{marker}[/]",
            )

        from rich.console import Group
        info_posizione = Text()
        if cluster_attivo is not None:
            colore = COLORI_CLUSTER[cluster_attivo % len(COLORI_CLUSTER)]
            info_posizione = Text(
                f"\n  Posizione corrente: cluster [{cluster_attivo}] ",
                style="dim",
            )
            info_posizione.append("◄ sei qui", style=f"bold {colore}")
        else:
            info_posizione = Text("\n  Posizione corrente: non determinata", style="dim")

        return Group(tabella, info_posizione)

    def descrizione(self) -> str:
        dati = self._estrai_dati_cluster()

        if not dati:
            return "I cluster semantici non sono ancora stati calcolati. Servono almeno 10 vettori nello spazio."

        n_cluster = len(dati)
        cluster_attivo = self._cluster_corrente()

        # Cluster più grande
        cluster_max = max(dati, key=lambda x: x[0])
        n_max = cluster_max[0]
        label_max = cluster_max[3]

        # Coesione media
        coesione_media = sum(d[2] for d in dati) / n_cluster if n_cluster > 0 else 0

        parti = [f"Lo spazio è diviso in {n_cluster} zone semantiche distinte."]

        parti.append(
            f"La zona dominante è '{label_max}' con {n_max} punti."
        )

        if cluster_attivo is not None and cluster_attivo < len(dati):
            _, temi_attivi, _, label_attivo = dati[cluster_attivo]
            parti.append(f"Il modello si trova attualmente nella zona '{label_attivo}'.")

        if coesione_media > 0.7:
            parti.append("I cluster sono molto coesi — argomenti ben definiti e distinti.")
        elif coesione_media < 0.4:
            parti.append("I cluster sono dispersi — gli argomenti si sovrappongono molto.")

        return " ".join(parti)

    def _estrai_dati_cluster(self) -> List[Tuple[int, List[str], float, str]]:
        """
        Estrae dati dai cluster.

        Returns:
            Lista di (n_punti, temi, coesione, label) per ogni cluster.
        """
        if not self._cluster:
            return []

        try:
            clusters = getattr(self._cluster, "_clusters", [])
            if not clusters:
                return []

            risultati = []
            for c in clusters:
                n_punti = getattr(c, "dimensione", 1)
                desc = getattr(c, "descrizione", "") or f"zona {c.id}"
                # Coesione approssimata dalla norma del centroide
                try:
                    import numpy as np
                    coesione = float(np.linalg.norm(c.centroide))
                    coesione = min(1.0, coesione)
                except Exception:
                    coesione = 0.5
                label = desc[:23]
                risultati.append((n_punti, [], coesione, label))

            return risultati

        except Exception:
            return []

    def _cluster_corrente(self) -> Optional[int]:
        """Indice del cluster in cui si trova la posizione corrente."""
        if not self._cluster or not self._spazio:
            return None
        try:
            if not self._cluster.ha_clusters:
                return None
            pos = self._spazio.posizione_corrente()
            if pos is None:
                return None
            return self._cluster.cluster_per_vettore(pos)
        except Exception:
            return None
