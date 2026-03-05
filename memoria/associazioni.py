"""
MEMORIA/ASSOCIAZIONI — Rete di associazioni tra memorie.

Le memorie non esistono in isolamento.
"Pizza" ricorda "Italia", "Italia" ricorda "estate", "estate" ricorda "mare".
Questo è il fenomeno del spreading activation — l'attivazione si propaga
attraverso la rete di associazioni.

La rete di associazioni è un grafo dove:
  - Nodi = tracce di memoria (identificate dal loro ID)
  - Archi = similarità coseno tra le tracce (peso = forza del legame)

Il peso degli archi non è statico:
  - Aumenta ogni volta che due memorie vengono recuperate insieme
  - Decade nel tempo se non vengono attivate
  - È asimmetrico: A→B può essere più forte di B→A
    (pensare a "Italia" fa venire in mente "pizza" più spesso del contrario)

Lo spreading activation:
  Dato un seed (una traccia attivata), l'attivazione si propaga:
  - Il seed ha attivazione 1.0
  - I vicini del seed ricevono attivazione = attivazione_seed * peso_arco
  - I vicini dei vicini ricevono attivazione * peso_arco^2
  - Si ferma dopo N passi (di default 2-3)
  - Le tracce più attivate vengono recuperate

Questo cattura le associazioni indirette:
  L'utente menziona "Python" → attiva "codice" → attiva "progetto"
  → attiva "deadline" → anche se l'utente non ha detto "deadline",
  il sistema capisce che potrebbe essere rilevante.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterator, List, Optional, Set, Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

PESO_INIZIALE = 0.1             # Peso iniziale di una nuova connessione
PESO_MAX = 1.0                  # Peso massimo di una connessione
DECAY_RATE = 0.995              # Decadimento per ciclo di decay
DECAY_MIN = 0.01                # Sotto questo peso, la connessione viene rimossa
RINFORZO_PER_CO_ATTIVAZIONE = 0.05  # Quanto si rafforza un arco quando i due nodi vengono attivati insieme
PASSI_PROPAGAZIONE = 2          # Passi di spreading activation


# ══════════════════════════════════════════════════════════════════
# ARCO
# ══════════════════════════════════════════════════════════════════

@dataclass
class Arco:
    """Un arco nella rete di associazioni."""
    nodo_a: int
    nodo_b: int
    peso: float = PESO_INIZIALE
    attivazioni: int = 1
    asimmetria: float = 0.0        # Quanto è più forte A→B rispetto a B→A
    ultimo_rinforzo: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def peso_a_verso_b(self) -> float:
        """Peso della connessione da A verso B (con asimmetria)."""
        return min(PESO_MAX, self.peso * (1.0 + self.asimmetria))

    @property
    def peso_b_verso_a(self) -> float:
        """Peso della connessione da B verso A."""
        return min(PESO_MAX, self.peso * (1.0 - self.asimmetria * 0.5))

    def rinforza(self, delta: float = RINFORZO_PER_CO_ATTIVAZIONE):
        """Rinforza il legame tra i due nodi."""
        self.peso = min(PESO_MAX, self.peso + delta)
        self.attivazioni += 1
        self.ultimo_rinforzo = datetime.now().isoformat()

    def decade(self, rate: float = DECAY_RATE):
        """Applica il decadimento al peso dell'arco."""
        self.peso *= rate


# ══════════════════════════════════════════════════════════════════
# RETE ASSOCIATIVA
# ══════════════════════════════════════════════════════════════════

class ReteAssociativa:
    """
    Grafo di associazioni tra tracce di memoria.

    Mantiene la struttura in memoria con persistenza su DB.
    Supporta spreading activation per trovare memorie associative
    indirettamente collegate al contesto corrente.

    La rete viene costruita in due modi:
    1. Automaticamente: quando due tracce vengono recuperate insieme,
       il loro arco si rinforza (co-activation → Hebbian learning)
    2. Esplicitamente: quando l'embedding di due tracce è molto simile,
       viene creato un arco iniziale

    Uso:
        rete = ReteAssociativa(db=db)
        rete.carica_da_db()
        rete.collega(id1=5, id2=12, peso=0.7)
        rete.registra_co_attivazione([5, 8, 12])  # recuperati insieme
        associati = rete.trova_associati(id=5, n=5)
        attivati = rete.propaga_attivazione(seed_ids=[5])
    """

    def __init__(self, db=None):
        self._db = db
        # Struttura: {id_nodo: {id_vicino: Arco}}
        self._adiacenza: Dict[int, Dict[int, Arco]] = defaultdict(dict)
        self._n_archi: int = 0
        self._n_propagazioni: int = 0

    # ── Costruzione della rete ───────────────────────────────

    def carica_da_db(self) -> int:
        """
        Carica gli archi dal DB.

        Returns:
            Numero di archi caricati.
        """
        if not self._db:
            return 0

        # La rete usa le sinapsi concettuali esistenti come base
        sinapsi = self._db.top_sinapsi(n=5000)
        for concetto_a, concetto_b, peso, attivazioni in sinapsi:
            # Le sinapsi usano stringhe (concetti), la rete usa ID
            # Per ora skippiamo il caricamento delle sinapsi vecchie
            # La rete crescerà dalle nuove co-attivazioni
            pass

        return 0

    def collega(
        self,
        id1: int,
        id2: int,
        peso: float = PESO_INIZIALE,
        asimmetria: float = 0.0,
    ) -> None:
        """
        Crea o aggiorna un arco tra due nodi.

        Args:
            id1, id2:     ID delle tracce da collegare.
            peso:         Peso iniziale (0.0-1.0).
            asimmetria:   Se > 0, id1→id2 è più forte; se < 0, id2→id1 è più forte.
        """
        # Arco canonico: id minore → id maggiore (per evitare duplicati)
        a, b = min(id1, id2), max(id1, id2)
        asim = asimmetria if id1 < id2 else -asimmetria

        if b in self._adiacenza[a]:
            # Arco esistente: rinforza
            self._adiacenza[a][b].rinforza(delta=peso * 0.5)
        else:
            # Nuovo arco
            arco = Arco(nodo_a=a, nodo_b=b, peso=peso, asimmetria=asim)
            self._adiacenza[a][b] = arco
            self._n_archi += 1

    def collega_batch(self, coppie: List[Tuple[int, int, float]]) -> None:
        """Collega più coppie di nodi in una sola operazione."""
        for id1, id2, peso in coppie:
            self.collega(id1, id2, peso)

    def costruisci_da_vettori(
        self,
        ids: List[int],
        vettori: List[np.ndarray],
        soglia_similarita: float = 0.5,
    ) -> int:
        """
        Costruisce automaticamente la rete dai vettori.

        Collega automaticamente le coppie con alta similarità.
        Usato all'avvio per inizializzare la rete dai dati esistenti.

        Args:
            ids:               ID delle tracce.
            vettori:           Vettori corrispondenti.
            soglia_similarita: Similarità minima per creare un arco.

        Returns:
            Numero di archi creati.
        """
        if len(ids) < 2:
            return 0

        matrice = np.stack(vettori)        # (N, dim)
        sim_matrix = matrice @ matrice.T   # (N, N)

        n_creati = 0
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                sim = float(sim_matrix[i, j])
                if sim >= soglia_similarita:
                    self.collega(ids[i], ids[j], peso=sim)
                    n_creati += 1

        return n_creati

    # ── Co-attivazione ───────────────────────────────────────

    def registra_co_attivazione(self, ids_attivati: List[int]) -> None:
        """
        Registra che un insieme di tracce è stato attivato insieme.

        Hebbian learning: "neurons that fire together, wire together."
        Quando due tracce vengono recuperate nello stesso turno,
        il loro legame si rinforza.

        Args:
            ids_attivati: Lista di ID recuperati insieme nel turno corrente.
        """
        if len(ids_attivati) < 2:
            return

        # Rinforza tutti i legami tra le tracce co-attivate
        for i in range(len(ids_attivati)):
            for j in range(i + 1, len(ids_attivati)):
                self.collega(
                    ids_attivati[i],
                    ids_attivati[j],
                    peso=RINFORZO_PER_CO_ATTIVAZIONE
                )

        # Salva nel DB se disponibile
        if self._db:
            self._persisti_rinforzi(ids_attivati)

    # ── Ricerca nella rete ───────────────────────────────────

    def trova_associati(
        self,
        id: int,
        n: int = 5,
        escludi: Set[int] = None,
    ) -> List[Tuple[int, float]]:
        """
        Trova i nodi direttamente associati a un nodo.

        Args:
            id:       ID del nodo sorgente.
            n:        Numero di vicini da restituire.
            escludi:  Set di ID da escludere.

        Returns:
            Lista di (id_vicino, peso) ordinata per peso decrescente.
        """
        vicini = []

        # Cerca in entrambe le direzioni (a→b e b→a)
        for b, arco in self._adiacenza.get(id, {}).items():
            if escludi and b in escludi:
                continue
            vicini.append((b, arco.peso_a_verso_b))

        for a, vicini_a in self._adiacenza.items():
            if a == id:
                continue
            if id in vicini_a:
                arco = vicini_a[id]
                if escludi and a in escludi:
                    continue
                # Controlla se già incluso nella direzione opposta
                if not any(v[0] == a for v in vicini):
                    vicini.append((a, arco.peso_b_verso_a))

        vicini.sort(key=lambda x: x[1], reverse=True)
        return vicini[:n]

    def propaga_attivazione(
        self,
        seed_ids: List[int],
        passi: int = PASSI_PROPAGAZIONE,
        decay_propagazione: float = 0.5,
    ) -> Dict[int, float]:
        """
        Spreading activation dalla lista di seed.

        Algoritmo BFS pesato:
        1. I seed partono con attivazione 1.0
        2. L'attivazione si propaga ai vicini: att_vicino += att_seed * peso_arco
        3. La propagazione decade: att *= decay_propagazione per ogni passo
        4. I nodi già visitati non ricevono altra attivazione (evita cicli)

        Args:
            seed_ids:            Nodi di partenza dell'attivazione.
            passi:               Numero di passi di propagazione.
            decay_propagazione:  Quanto decade l'attivazione a ogni passo.

        Returns:
            Dict {id_nodo: livello_attivazione} per tutti i nodi attivati.
        """
        self._n_propagazioni += 1

        attivazioni: Dict[int, float] = {}
        for id in seed_ids:
            attivazioni[id] = 1.0

        coda = deque([(id, 1.0, 0) for id in seed_ids])  # (id, att, passo)
        visitati: Set[int] = set(seed_ids)

        while coda:
            nodo_corrente, att_corrente, passo = coda.popleft()

            if passo >= passi:
                continue

            for vicino, peso in self.trova_associati(nodo_corrente, n=10):
                if vicino in visitati:
                    continue

                nuova_att = att_corrente * peso * decay_propagazione

                if nuova_att < 0.01:
                    continue

                attivazioni[vicino] = attivazioni.get(vicino, 0.0) + nuova_att
                visitati.add(vicino)
                coda.append((vicino, nuova_att, passo + 1))

        return attivazioni

    def nodi_piu_attivati(
        self,
        seed_ids: List[int],
        n: int = 5,
        escludi_seed: bool = True,
    ) -> List[Tuple[int, float]]:
        """
        Trova i nodi più attivati dallo spreading activation.

        Utile per trovare memorie associativamente rilevanti
        senza che siano state esplicitamente cercate.

        Args:
            seed_ids:     Nodi di partenza.
            n:            Numero di risultati.
            escludi_seed: Se True, non include i seed nei risultati.

        Returns:
            Lista di (id, attivazione) ordinata per attivazione decrescente.
        """
        attivazioni = self.propaga_attivazione(seed_ids)

        seed_set = set(seed_ids) if escludi_seed else set()
        risultati = [
            (id, att)
            for id, att in attivazioni.items()
            if id not in seed_set
        ]
        risultati.sort(key=lambda x: x[1], reverse=True)
        return risultati[:n]

    # ── Decadimento ──────────────────────────────────────────

    def decadi(self, rate: float = DECAY_RATE) -> int:
        """
        Applica il decadimento a tutti gli archi.

        Gli archi che scendono sotto DECAY_MIN vengono rimossi.

        Returns:
            Numero di archi rimossi.
        """
        da_rimuovere = []

        for a in list(self._adiacenza.keys()):
            for b in list(self._adiacenza[a].keys()):
                self._adiacenza[a][b].decade(rate)
                if self._adiacenza[a][b].peso < DECAY_MIN:
                    da_rimuovere.append((a, b))

        for a, b in da_rimuovere:
            del self._adiacenza[a][b]
            if not self._adiacenza[a]:
                del self._adiacenza[a]
            self._n_archi -= 1

        return len(da_rimuovere)

    # ── Persistenza ──────────────────────────────────────────

    def _persisti_rinforzi(self, ids: List[int]) -> None:
        """Salva i rinforzi nel DB (usa la tabella sinapsi_concettuali come proxy)."""
        # Per ora usiamo la tabella sinapsi_concettuali come storage
        # In futuro potremmo aggiungere una tabella dedicata
        pass

    # ── Analisi ──────────────────────────────────────────────

    def cluster_associativi(self) -> List[Set[int]]:
        """
        Trova i cluster di nodi densamente connessi.

        Usa Union-Find (componenti connesse) sugli archi con peso > soglia.
        """
        SOGLIA_CLUSTER = 0.4

        # Union-Find semplice
        parent: Dict[int, int] = {}

        def trova(x):
            if x not in parent:
                parent[x] = x
            if parent[x] != x:
                parent[x] = trova(parent[x])
            return parent[x]

        def unisci(x, y):
            parent[trova(x)] = trova(y)

        for a, vicini in self._adiacenza.items():
            for b, arco in vicini.items():
                if arco.peso >= SOGLIA_CLUSTER:
                    unisci(a, b)

        # Raggruppa per componente
        componenti: Dict[int, Set[int]] = defaultdict(set)
        for nodo in set(list(self._adiacenza.keys())):
            rad = trova(nodo)
            componenti[rad].add(nodo)

        return [c for c in componenti.values() if len(c) > 1]

    def nodi_hub(self, n: int = 5) -> List[Tuple[int, int]]:
        """
        Trova i nodi più connessi (hub della rete).

        I nodi hub sono "concetti centrali" — quelli che collegano
        più aree tematiche diverse.

        Returns:
            Lista di (id_nodo, grado) per grado decrescente.
        """
        gradi: Dict[int, int] = defaultdict(int)

        for a, vicini in self._adiacenza.items():
            for b in vicini:
                gradi[a] += 1
                gradi[b] += 1

        ordinati = sorted(gradi.items(), key=lambda x: x[1], reverse=True)
        return ordinati[:n]

    # ── Statistiche ──────────────────────────────────────────

    def statistiche(self) -> Dict:
        """Statistiche della rete."""
        n_nodi = len(set(
            a for a in self._adiacenza
        ) | set(
            b for vicini in self._adiacenza.values() for b in vicini
        ))
        pesi = [
            arco.peso
            for vicini in self._adiacenza.values()
            for arco in vicini.values()
        ]
        return {
            "n_nodi": n_nodi,
            "n_archi": self._n_archi,
            "peso_medio": round(sum(pesi) / max(1, len(pesi)), 3),
            "peso_max": round(max(pesi) if pesi else 0.0, 3),
            "n_propagazioni": self._n_propagazioni,
            "n_cluster": len(self.cluster_associativi()),
        }

    def __repr__(self) -> str:
        return (f"ReteAssociativa(nodi={len(self._adiacenza)}, "
                f"archi={self._n_archi})")
