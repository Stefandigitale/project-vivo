"""
VETTORI/CLUSTERING — Raggruppamento semantico dei vettori.

Il clustering risponde alla domanda: "Di cosa si parla qui?"

Quando il modello si trova in una certa zona del vector space,
il cluster dominante descrive l'area tematica. I cluster sono
aree del vector space dove i concetti si raggruppano naturalmente.

Esempi di cluster che potrebbero emergere:
  - "conversazioni tecniche" (Python, API, codice...)
  - "riflessioni personali" (vita, emozioni, progetti...)
  - "ricordi specifici" (eventi passati, persone...)
  - "idee e concetti astratti" (filosofia, AI, futuro...)

Il clustering è dinamico: si ricalcola periodicamente
man mano che nuovi vettori entrano nel sistema.

Algoritmo:
  K-means semplice su numpy (no sklearn).
  K viene scelto automaticamente con una stima euristica.
  I cluster vengono descritti usando i testi delle entità vicine
  al centroide (non un modello separato — solo le parole chiave).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

K_MIN = 2          # Numero minimo di cluster
K_MAX = 15         # Numero massimo di cluster
K_ITER = 20        # Iterazioni K-means
K_TENTATIVI = 3    # Tentativi con K diversi (usa il migliore)

# Soglia di stabilità: se la variazione inertia è < EPSILON, ferma
EPSILON_INERTIA = 1e-4

# Numero di parole chiave per descrivere un cluster
N_PAROLE_CLUSTER = 5


# ══════════════════════════════════════════════════════════════════
# STRUTTURE DATI
# ══════════════════════════════════════════════════════════════════

@dataclass
class Cluster:
    """
    Un cluster semantico nel vector space.

    Rappresenta un raggruppamento naturale di concetti vicini.
    """
    id: int
    centroide: np.ndarray              # centro geometrico del cluster
    dimensione: int = 0                # numero di punti nel cluster
    descrizione: str = ""              # descrizione testuale auto-generata
    parole_chiave: List[str] = field(default_factory=list)
    inertia: float = 0.0               # dispersione interna (più basso = più compatto)
    ids_membri: List[int] = field(default_factory=list)

    def distanza_dal_centroide(self, vettore: np.ndarray) -> float:
        """Distanza coseno di un vettore dal centroide."""
        sim = float(np.dot(self.centroide, vettore))
        return 1.0 - max(-1.0, min(1.0, sim))

    def contiene(self, vettore: np.ndarray, soglia: float = 0.3) -> bool:
        """True se un vettore è 'dentro' questo cluster (distanza < soglia)."""
        return self.distanza_dal_centroide(vettore) < soglia

    def __repr__(self) -> str:
        return (f"Cluster(id={self.id}, "
                f"size={self.dimensione}, "
                f"desc={self.descrizione!r})")


@dataclass
class RisultatoClustering:
    """Risultato di una sessione di clustering."""
    cluster: List[Cluster]
    labels: List[int]                  # assegnazione di ogni punto
    inertia_totale: float
    k: int
    tempo_ms: float
    n_iterazioni: int


# ══════════════════════════════════════════════════════════════════
# ALGORITMO K-MEANS
# ══════════════════════════════════════════════════════════════════

def _kmeans(
    vettori: np.ndarray,
    k: int,
    n_iter: int = K_ITER,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """
    K-means su vettori normalizzati (cosine k-means).

    Usa la cosine distance invece della euclidea, più appropriata
    per vettori di embedding normalizzati.

    Args:
        vettori:  np.ndarray shape (N, dim), normalizzati L2.
        k:        Numero di cluster.
        n_iter:   Iterazioni massime.
        seed:     Seme per la riproducibilità.

    Returns:
        (centroidi, labels, inertia, n_iterazioni_effettive)
        centroidi: shape (k, dim)
        labels: shape (N,) — indice cluster per ogni punto
        inertia: somma delle distanze dai centroidi (più basso = meglio)
    """
    n, dim = vettori.shape
    rng = np.random.RandomState(seed)

    # Inizializzazione K-means++ (migliore di random)
    centroidi = _init_kmeanspp(vettori, k, rng)

    labels = np.zeros(n, dtype=np.int32)
    inertia = float("inf")

    for iterazione in range(n_iter):
        # Assegnazione: ogni punto va al centroide più vicino
        # Con cosine similarity: più alto = più vicino
        similarita = vettori @ centroidi.T  # (N, k)
        nuovi_labels = np.argmax(similarita, axis=1)

        # Calcola inertia (1 - cosine_sim per ogni punto al suo centroide)
        nuova_inertia = sum(
            1.0 - float(vettori[i] @ centroidi[nuovi_labels[i]])
            for i in range(n)
        )

        # Aggiornamento centroidi
        nuovi_centroidi = np.zeros_like(centroidi)
        for cluster_id in range(k):
            mask = nuovi_labels == cluster_id
            if mask.sum() > 0:
                media = vettori[mask].mean(axis=0)
                norma = np.linalg.norm(media)
                if norma > 1e-8:
                    nuovi_centroidi[cluster_id] = media / norma
                else:
                    nuovi_centroidi[cluster_id] = centroidi[cluster_id]
            else:
                # Cluster vuoto: reinizializza con un punto casuale
                nuovi_centroidi[cluster_id] = vettori[rng.randint(0, n)]

        # Verifica convergenza
        labels = nuovi_labels
        delta_inertia = abs(inertia - nuova_inertia)
        inertia = nuova_inertia
        centroidi = nuovi_centroidi

        if delta_inertia < EPSILON_INERTIA and iterazione > 2:
            return centroidi, labels, inertia, iterazione + 1

    return centroidi, labels, inertia, n_iter


def _init_kmeanspp(
    vettori: np.ndarray,
    k: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    """
    Inizializzazione K-means++.

    Scegli i centroidi iniziali con probabilità proporzionale
    alla distanza dai centroidi già scelti.
    Questo riduce il numero di iterazioni necessarie e migliora
    la qualità del risultato.
    """
    n = len(vettori)
    centroidi = [vettori[rng.randint(0, n)]]

    for _ in range(k - 1):
        # Distanza di ogni punto dal centroide più vicino già scelto
        c_matrix = np.stack(centroidi, axis=0)          # (n_già_scelti, dim)
        sim = vettori @ c_matrix.T                        # (N, n_già_scelti)
        distanze = 1.0 - sim.max(axis=1)                 # (N,)
        distanze = np.maximum(distanze, 0.0)

        # Scegli il prossimo centroide con probabilità proporzionale alla distanza
        somma = distanze.sum()
        if somma < 1e-8:
            idx = rng.randint(0, n)
        else:
            prob = distanze / somma
            idx = rng.choice(n, p=prob)

        centroidi.append(vettori[idx])

    return np.stack(centroidi, axis=0)


def _scegli_k(n_punti: int) -> int:
    """
    Stima automatica del numero ottimale di cluster.

    Regola euristica basata sulla dimensione del dataset:
    - Piccolo (<20 punti): 2-3 cluster
    - Medio (20-100): 3-6 cluster
    - Grande (100+): sqrt(n/2) cluster, max K_MAX
    """
    if n_punti < 10:
        return 2
    elif n_punti < 20:
        return 3
    elif n_punti < 50:
        return 4
    elif n_punti < 100:
        return 5
    else:
        k = int(np.sqrt(n_punti / 2))
        return max(K_MIN, min(K_MAX, k))


# ══════════════════════════════════════════════════════════════════
# CLUSTER ENGINE
# ══════════════════════════════════════════════════════════════════

class ClusterEngine:
    """
    Motore di clustering semantico per il vector space.

    Si usa per:
    1. Raggruppare i vettori in aree tematiche
    2. Trovare il cluster dove si trova il modello adesso
    3. Descrivere la zona tematica in linguaggio naturale
    4. Visualizzare la struttura dello spazio

    Il clustering viene ricalcolato periodicamente (non a ogni inserimento).
    Tra un ricalcolo e l'altro, si usa la distanza dai centroidi esistenti.

    Uso:
        engine = ClusterEngine()
        risultato = engine.calcola(vettori, testi)
        cluster_id = engine.cluster_per_vettore(vettore_query)
        desc = engine.descrivi_cluster(cluster_id)
    """

    def __init__(self):
        self._clusters: List[Cluster] = []
        self._ultimo_calcolo: float = 0.0
        self._n_vettori_al_calcolo: int = 0

    @property
    def ha_clusters(self) -> bool:
        """True se il clustering è stato calcolato."""
        return len(self._clusters) > 0

    @property
    def n_clusters(self) -> int:
        return len(self._clusters)

    # ── Calcolo clustering ───────────────────────────────────

    def calcola(
        self,
        vettori: np.ndarray,
        testi: List[str],
        ids: List[int] = None,
        k: int = None,
    ) -> RisultatoClustering:
        """
        Esegui il clustering su un insieme di vettori.

        Args:
            vettori:  np.ndarray shape (N, dim), normalizzati L2.
            testi:    Testi corrispondenti ai vettori (per le descrizioni).
            ids:      ID corrispondenti (optional).
            k:        Numero di cluster. Se None, stimato automaticamente.

        Returns:
            RisultatoClustering con cluster descritti.
        """
        n = len(vettori)
        if n < K_MIN * 2:
            # Troppo pochi punti per clustrare
            cluster_unico = Cluster(
                id=0,
                centroide=vettori.mean(axis=0),
                dimensione=n,
                descrizione="(unico cluster)",
                parole_chiave=[],
                ids_membri=list(ids or range(n)),
            )
            self._clusters = [cluster_unico]
            return RisultatoClustering(
                cluster=[cluster_unico],
                labels=[0] * n,
                inertia_totale=0.0,
                k=1,
                tempo_ms=0.0,
                n_iterazioni=0,
            )

        t0 = time.monotonic()
        k_scelto = k or _scegli_k(n)
        k_scelto = min(k_scelto, n // 2)  # Non più cluster che la metà dei punti

        # Esegui K-means (con tentativi multipli, usa il migliore)
        miglior_inertia = float("inf")
        migliori_centroidi = None
        migliori_labels = None
        miglior_n_iter = 0

        for tentativo in range(K_TENTATIVI):
            centroidi, labels, inertia, n_iter = _kmeans(
                vettori, k_scelto, seed=42 + tentativo)
            if inertia < miglior_inertia:
                miglior_inertia = inertia
                migliori_centroidi = centroidi
                migliori_labels = labels
                miglior_n_iter = n_iter

        tempo_ms = (time.monotonic() - t0) * 1000

        # Costruisci oggetti Cluster con descrizioni
        clusters = []
        for cluster_id in range(k_scelto):
            mask = migliori_labels == cluster_id
            if not mask.any():
                continue

            ids_membri = [ids[i] if ids else i for i, m in enumerate(mask) if m]
            testi_membri = [testi[i] for i, m in enumerate(mask) if m]
            centroide = migliori_centroidi[cluster_id]
            inertia_cluster = float(
                sum(1.0 - float(vettori[i] @ centroide)
                    for i, m in enumerate(mask) if m)
            )

            parole_chiave = self._estrai_parole_chiave(testi_membri)
            descrizione = self._descrivi(parole_chiave, len(ids_membri))

            clusters.append(Cluster(
                id=cluster_id,
                centroide=centroide,
                dimensione=int(mask.sum()),
                descrizione=descrizione,
                parole_chiave=parole_chiave,
                inertia=inertia_cluster,
                ids_membri=ids_membri,
            ))

        self._clusters = clusters
        self._ultimo_calcolo = time.time()
        self._n_vettori_al_calcolo = n

        return RisultatoClustering(
            cluster=clusters,
            labels=migliori_labels.tolist(),
            inertia_totale=miglior_inertia,
            k=k_scelto,
            tempo_ms=tempo_ms,
            n_iterazioni=miglior_n_iter,
        )

    def calcola_da_spazio(self, spazio, n_max: int = 500) -> Optional[RisultatoClustering]:
        """
        Calcola il clustering dai vettori nel VectorSpace.

        Args:
            spazio: Istanza VectorSpace.
            n_max:  Numero massimo di vettori da usare.

        Returns:
            RisultatoClustering o None se non ci sono abbastanza dati.
        """
        if spazio._db is None:
            return None

        rows = spazio._db.ultimi_vettori_spazio(n=n_max)
        if len(rows) < K_MIN * 2:
            return None

        vettori = np.stack([row[3] for row in rows])
        testi = [row[2] for row in rows]
        ids = [row[0] for row in rows]

        return self.calcola(vettori, testi, ids)

    # ── Assegnazione ─────────────────────────────────────────

    def cluster_per_vettore(self, vettore: np.ndarray) -> int:
        """
        Trova il cluster a cui appartiene un vettore.

        Returns:
            ID del cluster più vicino, o -1 se non ci sono cluster.
        """
        if not self._clusters:
            return -1

        migliore_id = -1
        migliore_sim = -float("inf")

        for cluster in self._clusters:
            sim = float(np.dot(vettore, cluster.centroide))
            if sim > migliore_sim:
                migliore_sim = sim
                migliore_id = cluster.id

        return migliore_id

    def cluster_per_id(self, cluster_id: int) -> Optional[Cluster]:
        """Restituisce un cluster per ID."""
        for c in self._clusters:
            if c.id == cluster_id:
                return c
        return None

    # ── Descrizioni ──────────────────────────────────────────

    def descrivi_cluster(self, cluster_id: int) -> str:
        """Descrizione testuale di un cluster."""
        c = self.cluster_per_id(cluster_id)
        if c is None:
            return "zona sconosciuta"
        return c.descrizione

    def descrivi_posizione(self, vettore: np.ndarray) -> str:
        """Descrizione della posizione di un vettore nello spazio."""
        if not self._clusters:
            return "spazio non ancora clusterizzato"

        cluster_id = self.cluster_per_vettore(vettore)
        c = self.cluster_per_id(cluster_id)
        if c is None:
            return "zona inesplorata"

        sim = float(np.dot(vettore, c.centroide))
        if sim > 0.9:
            vicinanza = "al centro di"
        elif sim > 0.7:
            vicinanza = "nella zona di"
        elif sim > 0.5:
            vicinanza = "ai margini di"
        else:
            vicinanza = "lontano da"

        return f"{vicinanza} '{c.descrizione}'"

    def mappa_testuale(self, larghezza: int = 60) -> str:
        """
        Rappresentazione testuale della mappa dei cluster.

        Utile per debug e visualizzazione terminale.
        """
        if not self._clusters:
            return "(nessun cluster calcolato)"

        righe = ["MAPPA CLUSTER:", ""]
        for c in sorted(self._clusters, key=lambda x: x.dimensione, reverse=True):
            barra = "█" * min(40, c.dimensione)
            righe.append(f"  [{c.id:2d}] {c.descrizione[:30]:<30} {barra} ({c.dimensione})")
        return "\n".join(righe)

    # ── Distanze tra cluster ─────────────────────────────────

    def distanza_tra_cluster(self, id1: int, id2: int) -> float:
        """Distanza coseno tra due centroidi di cluster."""
        c1 = self.cluster_per_id(id1)
        c2 = self.cluster_per_id(id2)
        if c1 is None or c2 is None:
            return 1.0
        sim = float(np.dot(c1.centroide, c2.centroide))
        return 1.0 - max(-1.0, min(1.0, sim))

    def cluster_vicini(self, cluster_id: int, n: int = 3) -> List[Tuple[int, float]]:
        """Trova i cluster più vicini a un dato cluster."""
        risultati = []
        for c in self._clusters:
            if c.id != cluster_id:
                d = self.distanza_tra_cluster(cluster_id, c.id)
                risultati.append((c.id, d))
        risultati.sort(key=lambda x: x[1])
        return risultati[:n]

    # ── Internals ────────────────────────────────────────────

    def _estrai_parole_chiave(
        self,
        testi: List[str],
        n: int = N_PAROLE_CLUSTER,
    ) -> List[str]:
        """
        Estrae le parole chiave più rappresentative di un cluster.

        Algoritmo:
        1. Conta la frequenza di ogni parola nei testi del cluster
        2. Filtra stopword e parole troppo corte
        3. Restituisce le N più frequenti

        Non usa TF-IDF perché non abbiamo un corpus di riferimento.
        La semplice frequenza funziona per estrarre i temi dominanti.
        """
        from terminale_vivo.vettori.embedding import STOPWORDS

        conteggi: Dict[str, int] = {}
        for testo in testi:
            parole = testo.lower().split()
            for parola in parole:
                # Pulizia minima
                parola = parola.strip(".,;:!?\"'()[]{}«»")
                if len(parola) < 3 or parola in STOPWORDS:
                    continue
                conteggi[parola] = conteggi.get(parola, 0) + 1

        if not conteggi:
            return []

        # Top N per frequenza
        ordinati = sorted(conteggi.items(), key=lambda x: x[1], reverse=True)
        return [p for p, _ in ordinati[:n]]

    def _descrivi(self, parole_chiave: List[str], n_membri: int) -> str:
        """Costruisce una descrizione testuale del cluster."""
        if not parole_chiave:
            return f"zona ({n_membri} punti)"
        return ", ".join(parole_chiave[:3])

    def __repr__(self) -> str:
        return f"ClusterEngine(k={self.n_clusters}, ricalcolo={self._ultimo_calcolo:.0f})"
