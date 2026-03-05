"""
VETTORI — Il motore del vector space di Terminale Vivo.

Questo package è il cuore dell'infrastruttura:
converte testo in geometria e geometria in significato.

Moduli:
  embedding   → testo → vettore (EmbeddingEngine)
  indice      → ricerca per prossimità (IndiceVettoriale)
  spazio      → la stanza dove il modello vive (VectorSpace)
  clustering  → raggruppamento semantico (ClusterEngine)
  navigazione → interpretazione del movimento (NavigatoreSpaziale)

Uso rapido:
  from terminale_vivo.vettori import VectorSpace, EmbeddingEngine
  engine = EmbeddingEngine(db=db)
  spazio = VectorSpace(db=db, engine=engine)
  spazio.carica_da_db()
  id = spazio.inserisci("primo messaggio", tipo="messaggio")
  risultati = spazio.cerca("qualcosa di simile")
"""

from terminale_vivo.vettori.embedding import EmbeddingEngine
from terminale_vivo.vettori.indice import IndiceVettoriale, RisultatoRicerca
from terminale_vivo.vettori.spazio import VectorSpace, EntitaSpazio, StatoPosizionale
from terminale_vivo.vettori.clustering import ClusterEngine, Cluster
from terminale_vivo.vettori.navigazione import NavigatoreSpaziale, AnalisiMovimento

__all__ = [
    "EmbeddingEngine",
    "IndiceVettoriale",
    "RisultatoRicerca",
    "VectorSpace",
    "EntitaSpazio",
    "StatoPosizionale",
    "ClusterEngine",
    "Cluster",
    "NavigatoreSpaziale",
    "AnalisiMovimento",
]
