"""
PROFILO/GRAFO — Grafo relazionale dell'utente.

Il profilo non è un dizionario piatto {"interessi": ["AI", "Sardegna"]}.
È una rete di relazioni tra concetti dove ogni nodo ha:
  - Un peso (quanto è rilevante questo attributo)
  - Una valenza (è qualcosa di positivo o negativo per l'utente?)
  - Un timestamp (quando abbiamo osservato questo)
  - Un vettore (posizione nel semantic space)

E ogni arco ha:
  - Un tipo di relazione (interesse, avversione, pattern, abitudine, identità)
  - Un peso (quanto è forte questa relazione)
  - Un contatore di osservazioni (quante volte l'abbiamo visto)

Esempio di grafo reale:
  "Steve" --[identità]--> "developer"
  "Steve" --[interessa]--> "AI"
  "AI" --[co-occorre]--> "vector space"
  "Steve" --[abita_a]--> "Sardegna"
  "Steve" --[lavora_con]--> "Python"
  "Python" --[co-occorre]--> "asyncio"
  "Steve" --[usa]--> "Chromebook"
  "Chromebook" --[limita]--> "RAM"
  "RAM" --[influenza]--> "architettura"

Questo grafo dice molto più di una lista di interessi.
Cattura le relazioni tra i concetti e come si connettono
all'identità dell'utente.

Il grafo si costruisce automaticamente osservando le conversazioni:
ogni volta che l'utente menziona qualcosa, i concetti vengono estratti
e le loro relazioni vengono mappate nel grafo.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════
# TIPI DI RELAZIONE
# ══════════════════════════════════════════════════════════════════

class Relazione:
    """Tipi di relazione nel grafo profilo."""
    INTERESSE = "interesse"          # L'utente mostra interesse per X
    AVVERSIONE = "avversione"        # L'utente evita o critica X
    IDENTITA = "identità"            # L'utente si identifica con X
    ABITUDINE = "abitudine"          # L'utente fa X regolarmente
    CONOSCE = "conosce"              # L'utente ha conoscenza di X
    USA = "usa"                      # L'utente usa X (tool, linguaggio, etc.)
    ABITA = "abita"                  # Dove vive/lavora
    CO_OCCORRE = "co_occorre"        # X e Y appaiono spesso insieme
    CAUSA = "causa"                  # X porta a Y nelle conversazioni
    PATTERN = "pattern"              # Pattern comunicativo ricorrente


# ══════════════════════════════════════════════════════════════════
# NODO DEL GRAFO
# ══════════════════════════════════════════════════════════════════

@dataclass
class NodoProfilo:
    """Un nodo nel grafo profilo (un concetto legato all'utente)."""
    label: str
    peso: float = 0.5               # Rilevanza (0=marginale, 1=centrale)
    valenza: float = 0.0            # Positivo o negativo per l'utente
    osservazioni: int = 1           # Quante volte è apparso
    primo_avvistamento: str = field(default_factory=lambda: datetime.now().isoformat())
    ultimo_avvistamento: str = field(default_factory=lambda: datetime.now().isoformat())
    categoria: str = "generico"     # 'persona', 'luogo', 'tool', 'concetto', etc.
    vettore: Optional[np.ndarray] = None  # Posizione nel semantic space

    def aggiorna(self, nuova_valenza: float = None, nuovo_peso: float = None):
        """Aggiorna il nodo con nuove osservazioni."""
        self.osservazioni += 1
        self.ultimo_avvistamento = datetime.now().isoformat()

        if nuova_valenza is not None:
            # Media mobile della valenza
            self.valenza = (self.valenza * (self.osservazioni - 1) + nuova_valenza) / self.osservazioni

        if nuovo_peso is not None:
            # Il peso aumenta con le osservazioni (fino a un massimo)
            self.peso = min(1.0, (self.peso * (self.osservazioni - 1) + nuovo_peso) / self.osservazioni)

    def forza(self) -> float:
        """Forza del nodo: combina peso e frequenza di osservazione."""
        frequenza_bonus = min(0.3, math.log(1 + self.osservazioni) / 10)
        return min(1.0, self.peso + frequenza_bonus)

    def __repr__(self) -> str:
        return f"Nodo({self.label!r}, peso={self.peso:.2f}, val={self.valenza:+.2f}, obs={self.osservazioni})"


# ══════════════════════════════════════════════════════════════════
# GRAFO PROFILO
# ══════════════════════════════════════════════════════════════════

import math

class GrafoProfilo:
    """
    Grafo relazionale che modella l'utente.

    Non è un dizionario di fatti sull'utente.
    È una rete di concetti connessi che emergono dalle conversazioni.

    La struttura dati:
      _nodi: Dict[str, NodoProfilo] — i concetti nel grafo
      _archi: Dict[(str,str,str), (float, int)] — (nodo_a, nodo_b, relazione) → (peso, osservazioni)

    Cresce organicamente: ogni messaggio aggiunge nodi e archi.
    Decade nel tempo: i concetti non menzionati perdono peso.
    Persiste nel DB: sopravvive tra sessioni.

    Uso:
        grafo = GrafoProfilo(db=db, engine=engine, nome_utente="Steve")
        grafo.carica_da_db()
        grafo.osserva("sto lavorando su un progetto Python con asyncio")
        grafo.osserva("sono stanco della complessità del codice")
        desc = grafo.descrivi()
        pattern = grafo.pattern_dominanti()
    """

    def __init__(self, db=None, engine=None, nome_utente: str = "utente"):
        self._db = db
        self._engine = engine
        self._nome_utente = nome_utente
        self._nodi: Dict[str, NodoProfilo] = {}
        # {(nodo_a, nodo_b, relazione): (peso, osservazioni)}
        self._archi: Dict[Tuple[str, str, str], Tuple[float, int]] = {}
        self._n_osservazioni: int = 0

    # ── Caricamento ──────────────────────────────────────────

    def carica_da_db(self) -> int:
        """Carica il grafo dal DB."""
        if not self._db:
            return 0

        archi_db = self._db.carica_grafo_profilo()
        for nodo_a, nodo_b, relazione, peso, osservazioni, ts in archi_db:
            # Crea i nodi se non esistono
            if nodo_a not in self._nodi:
                self._nodi[nodo_a] = NodoProfilo(label=nodo_a)
            if nodo_b not in self._nodi:
                self._nodi[nodo_b] = NodoProfilo(label=nodo_b)

            key = (nodo_a, nodo_b, relazione)
            self._archi[key] = (peso, osservazioni)

        return len(archi_db)

    # ── Osservazione ─────────────────────────────────────────

    def osserva(self, testo: str, tipo_input: str = "user") -> List[str]:
        """
        Analizza un testo e aggiorna il grafo profilo.

        Pipeline:
        1. Estrai entità/concetti dal testo
        2. Rileva la valenza del testo (positivo/negativo)
        3. Classifica il tipo di relazione (interesse, uso, abitudine, etc.)
        4. Aggiorna i nodi corrispondenti
        5. Crea archi tra concetti co-occorrenti
        6. Persisti nel DB

        Args:
            testo:      Testo da analizzare.
            tipo_input: 'user' o 'assistant'.

        Returns:
            Lista di concetti estratti.
        """
        self._n_osservazioni += 1

        # Estrai concetti
        concetti = self._estrai_concetti(testo)
        if not concetti:
            return []

        # Rileva valenza generale del testo
        valenza = self._rileva_valenza(testo)

        # Rileva relazioni
        relazioni_rilevate = self._rileva_relazioni(testo, concetti)

        # Aggiorna nodi
        for concetto in concetti:
            if concetto not in self._nodi:
                self._nodi[concetto] = NodoProfilo(
                    label=concetto,
                    valenza=valenza,
                    categoria=self._classifica_categoria(concetto),
                )
            else:
                self._nodi[concetto].aggiorna(nuova_valenza=valenza)

        # Crea archi per co-occorrenza
        for i in range(len(concetti)):
            for j in range(i + 1, len(concetti)):
                c_a, c_b = concetti[i], concetti[j]
                self._aggiungi_arco(c_a, c_b, Relazione.CO_OCCORRE, peso=0.3)

        # Applica relazioni rilevate esplicitamente
        for soggetto, oggetto, relazione, peso in relazioni_rilevate:
            self._aggiungi_arco(soggetto, oggetto, relazione, peso=peso)

        # Persisti
        if self._db:
            self._persisti_aggiornamenti(concetti)

        return concetti

    def aggiungi_fatto(
        self,
        soggetto: str,
        relazione: str,
        oggetto: str,
        peso: float = 0.8,
        valenza: float = 0.0,
    ) -> None:
        """
        Aggiunge un fatto esplicito al grafo.

        Uso: quando vogliamo aggiungere informazioni che sappiamo
        con certezza (es. "l'utente si chiama Steve").
        """
        for nodo in [soggetto, oggetto]:
            if nodo not in self._nodi:
                self._nodi[nodo] = NodoProfilo(label=nodo, valenza=valenza, peso=peso)

        self._aggiungi_arco(soggetto, oggetto, relazione, peso=peso)

        if self._db:
            self._db.salva_nodo_profilo(soggetto, oggetto, relazione, peso)

    # ── Query ────────────────────────────────────────────────

    def nodi_principali(self, n: int = 10) -> List[NodoProfilo]:
        """I nodi più rilevanti nel grafo (per forza)."""
        return sorted(
            self._nodi.values(),
            key=lambda n: n.forza(),
            reverse=True
        )[:n]

    def vicini(
        self,
        label: str,
        relazione: str = None,
        n: int = 5,
    ) -> List[Tuple[str, str, float]]:
        """
        Trova i nodi connessi a un nodo dato.

        Returns:
            Lista di (label_vicino, relazione, peso).
        """
        risultati = []
        for (a, b, rel), (peso, obs) in self._archi.items():
            if a == label or b == label:
                if relazione and rel != relazione:
                    continue
                vicino = b if a == label else a
                risultati.append((vicino, rel, peso))

        risultati.sort(key=lambda x: x[2], reverse=True)
        return risultati[:n]

    def pattern_dominanti(self, n: int = 5) -> List[str]:
        """
        Identifica i pattern più forti nel profilo.

        Returns:
            Lista di stringhe che descrivono i pattern.
        """
        pattern = []

        # Pattern 1: interessi principali
        interessi = [
            (a if b == self._nome_utente else b, peso)
            for (a, b, rel), (peso, _) in self._archi.items()
            if rel == Relazione.INTERESSE
        ]
        if interessi:
            interessi.sort(key=lambda x: x[1], reverse=True)
            top = ", ".join(c for c, _ in interessi[:3])
            pattern.append(f"Interessi principali: {top}")

        # Pattern 2: tool/tecnologie usate
        tools = [
            (a if b == self._nome_utente else b, peso)
            for (a, b, rel), (peso, _) in self._archi.items()
            if rel == Relazione.USA
        ]
        if tools:
            tools.sort(key=lambda x: x[1], reverse=True)
            top = ", ".join(c for c, _ in tools[:3])
            pattern.append(f"Tool/tecnologie: {top}")

        # Pattern 3: concetti più centrali (grado nel grafo)
        gradi: Dict[str, int] = defaultdict(int)
        for (a, b, _), _ in self._archi.items():
            gradi[a] += 1
            gradi[b] += 1
        if gradi:
            hub = sorted(gradi.items(), key=lambda x: x[1], reverse=True)[:3]
            top = ", ".join(c for c, _ in hub)
            pattern.append(f"Concetti centrali: {top}")

        # Pattern 4: valenza dominante
        if self._nodi:
            valenze = [n.valenza for n in self._nodi.values()]
            valenza_media = sum(valenze) / len(valenze)
            if valenza_media > 0.2:
                pattern.append("Tono generale: positivo e propositivo")
            elif valenza_media < -0.2:
                pattern.append("Tono generale: critico o cauto")

        return pattern[:n]

    def descrivi(self) -> str:
        """
        Descrizione narrativa del profilo utente.

        Genera un testo che riassume le informazioni nel grafo
        in modo leggibile per il system prompt.
        """
        if not self._nodi:
            return "(profilo non ancora costruito)"

        parti = []

        principali = self.nodi_principali(5)
        if principali:
            labels = [n.label for n in principali]
            parti.append(f"Concetti chiave: {', '.join(labels)}")

        pattern = self.pattern_dominanti(3)
        parti.extend(pattern)

        n_nodi = len(self._nodi)
        n_archi = len(self._archi)
        parti.append(f"Grafo: {n_nodi} concetti, {n_archi} relazioni")

        return "\n".join(parti)

    def a_dict_flat(self) -> Dict:
        """
        Converte il grafo in dizionario piatto per compatibilità.

        Utile per il PROFILO_PROMPT del vecchio sistema.
        """
        result = {
            "nodi_principali": [n.label for n in self.nodi_principali(8)],
            "n_relazioni": len(self._archi),
            "pattern": self.pattern_dominanti(3),
        }

        # Aggiunge info specifiche se presenti
        for relazione in [Relazione.INTERESSE, Relazione.USA, Relazione.IDENTITA]:
            items = [
                (a if b == self._nome_utente else b, peso)
                for (a, b, rel), (peso, _) in self._archi.items()
                if rel == relazione
            ]
            if items:
                items.sort(key=lambda x: x[1], reverse=True)
                result[relazione] = [c for c, _ in items[:5]]

        return result

    # ── Internals ────────────────────────────────────────────

    def _estrai_concetti(self, testo: str) -> List[str]:
        """
        Estrae concetti dal testo.

        Strategia semplice (senza NLP pesante):
        1. Tokenizza per parole
        2. Filtra stopword e parole troppo corte
        3. Unifica case (lowercase)
        4. Rileva bigram rilevanti (due parole significative consecutive)

        In futuro questo può essere potenziato con un modello NER leggero.
        """
        from terminale_vivo.vettori.embedding import STOPWORDS

        # Pulizia base
        testo_pulito = re.sub(r'[^\w\s\-àèéìòùáéíóú]', ' ', testo.lower())
        parole = testo_pulito.split()

        # Parole significative (non stopword, lunghezza minima)
        significative = [
            p for p in parole
            if len(p) >= 4 and p not in STOPWORDS
        ]

        # Bigram: coppie di parole consecutive significative
        bigram = []
        for i in range(len(significative) - 1):
            if (significative[i] in parole and significative[i+1] in parole):
                pos_a = parole.index(significative[i])
                pos_b = parole.index(significative[i+1], pos_a)
                if pos_b == pos_a + 1:  # consecutivi nel testo originale
                    bigram.append(f"{significative[i]} {significative[i+1]}")

        # Unisci e deduplicazione mantenendo ordine
        tutti = significative + bigram
        visti = set()
        unici = []
        for c in tutti:
            if c not in visti:
                visti.add(c)
                unici.append(c)

        return unici[:15]  # Max 15 concetti per testo

    def _rileva_valenza(self, testo: str) -> float:
        """
        Rileva la valenza emotiva di un testo (-1.0 a +1.0).

        Basata su keyword semplici. Non è sentimient analysis sofisticata
        ma è sufficiente per il profiling di base.
        """
        testo_lower = testo.lower()

        parole_positive = {
            "ottimo", "buono", "bello", "grande", "interessante", "utile",
            "piacere", "grazie", "bene", "perfetto", "funziona", "adoro",
            "amo", "mi piace", "eccellente", "fantastico", "bravo", "giusto",
        }
        parole_negative = {
            "male", "brutto", "difficile", "sbagliato", "errore", "problema",
            "non funziona", "odio", "detesto", "stanca", "stanco", "frustrante",
            "inutile", "lento", "rotto", "pessimo", "terribile", "noioso",
        }

        parole = set(testo_lower.split())
        positivi = len(parole & parole_positive)
        negativi = len(parole & parole_negative)

        if positivi + negativi == 0:
            return 0.0

        return (positivi - negativi) / (positivi + negativi)

    def _rileva_relazioni(
        self,
        testo: str,
        concetti: List[str],
    ) -> List[Tuple[str, str, str, float]]:
        """
        Rileva relazioni specifiche tra l'utente e i concetti.

        Returns:
            Lista di (soggetto, oggetto, relazione, peso).
        """
        relazioni = []
        testo_lower = testo.lower()
        nome = self._nome_utente.lower()

        # Segnali di interesse
        segnali_interesse = ["interessante", "mi interessa", "adoro", "mi piace", "voglio imparare"]
        for segnale in segnali_interesse:
            if segnale in testo_lower:
                for concetto in concetti[:3]:
                    relazioni.append((nome, concetto, Relazione.INTERESSE, 0.7))

        # Segnali di utilizzo
        segnali_uso = ["uso", "utilizzo", "lavoro con", "scrivo in", "sto usando"]
        for segnale in segnali_uso:
            if segnale in testo_lower:
                for concetto in concetti[:3]:
                    relazioni.append((nome, concetto, Relazione.USA, 0.8))

        # Segnali di avversione
        segnali_avversione = ["non mi piace", "odio", "evito", "troppo complicato"]
        for segnale in segnali_avversione:
            if segnale in testo_lower:
                for concetto in concetti[:2]:
                    relazioni.append((nome, concetto, Relazione.AVVERSIONE, 0.6))

        return relazioni

    def _classifica_categoria(self, concetto: str) -> str:
        """Classifica il tipo di concetto."""
        tools = {"python", "javascript", "rust", "go", "java", "kotlin", "swift",
                 "react", "django", "fastapi", "docker", "git", "linux", "bash",
                 "asyncio", "numpy", "sqlite", "mistral", "anthropic", "claude"}
        luoghi = {"sardegna", "italia", "milano", "roma", "cagliari", "palmette"}

        c_lower = concetto.lower()
        if c_lower in tools:
            return "tool"
        elif c_lower in luoghi:
            return "luogo"
        elif len(concetto.split()) > 1:
            return "concetto"
        else:
            return "generico"

    def _aggiungi_arco(
        self,
        a: str,
        b: str,
        relazione: str,
        peso: float = 0.5,
    ) -> None:
        """Aggiunge o aggiorna un arco nel grafo."""
        # Normalizza la direzione (ordine canonico)
        nodo_a, nodo_b = (a, b) if a <= b else (b, a)
        key = (nodo_a, nodo_b, relazione)

        if key in self._archi:
            peso_corrente, obs = self._archi[key]
            nuovo_peso = min(1.0, (peso_corrente * obs + peso) / (obs + 1))
            self._archi[key] = (nuovo_peso, obs + 1)
        else:
            self._archi[key] = (peso, 1)

    def _persisti_aggiornamenti(self, concetti_aggiornati: List[str]) -> None:
        """Salva nel DB gli archi aggiornati."""
        for (a, b, rel), (peso, obs) in self._archi.items():
            if a in concetti_aggiornati or b in concetti_aggiornati:
                self._db.salva_nodo_profilo(a, b, rel, peso)

    def statistiche(self) -> Dict:
        """Statistiche del grafo."""
        return {
            "n_nodi": len(self._nodi),
            "n_archi": len(self._archi),
            "n_osservazioni": self._n_osservazioni,
            "nodi_principali": [n.label for n in self.nodi_principali(3)],
        }
