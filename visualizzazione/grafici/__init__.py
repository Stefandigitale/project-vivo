"""
VISUALIZZAZIONE/GRAFICI — Widget grafici ASCII.

Ogni widget produce:
  - Una visualizzazione ASCII/Unicode usando Rich
  - Una descrizione in linguaggio naturale di cosa mostra

Widget disponibili:
  GraficoPosizioneVettoriale  — scatter 2D dello spazio vettoriale (PCA)
  GraficoMemoria              — curva di decadimento (Ebbinghaus)
  GraficoEmozioni             — timeline valenza/intensità
  GraficoProfilo              — mappa grafo relazionale
  GraficoCluster              — mappa dei cluster semantici
  GraficoMovimento            — traiettoria nello spazio
"""

from terminale_vivo.visualizzazione.grafici.posizione import GraficoPosizioneVettoriale
from terminale_vivo.visualizzazione.grafici.memoria import GraficoMemoria
from terminale_vivo.visualizzazione.grafici.emozioni import GraficoEmozioni
from terminale_vivo.visualizzazione.grafici.profilo import GraficoProfilo
from terminale_vivo.visualizzazione.grafici.cluster import GraficoCluster
from terminale_vivo.visualizzazione.grafici.movimento import GraficoMovimento

__all__ = [
    "GraficoPosizioneVettoriale",
    "GraficoMemoria",
    "GraficoEmozioni",
    "GraficoProfilo",
    "GraficoCluster",
    "GraficoMovimento",
]
