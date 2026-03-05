"""
COGNIZIONE/STATO — Stato cognitivo derivato dalla geometria vettoriale.

Lo StatoCognitivo è una vista integrata di tutto quello che si sa
sull'istante corrente:
  - Dove si trova il modello nello spazio vettoriale
  - Con che velocità si sta muovendo
  - In quale zona emotiva si trova (valenza)
  - Quanto è coerente il movimento (momentum)
  - Quale cluster semantico domina
  - Quanto il profilo utente è conosciuto
  - Quale "modalità" è più appropriata (esplorazione, profondità, cura, ecc.)

La Modalità è l'output principale: una stringa che istruisce il modello
su come comportarsi in questo momento specifico.

Non è un sistema di regole rigide — è una lettura della situazione.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════
# MODALITÀ COGNITIVA
# ══════════════════════════════════════════════════════════════════

class ModalitaCognitiva(str, Enum):
    """
    La modalità cognitiva corrente del sistema.

    Determina l'approccio alla risposta:
    ogni modalità ha una "personalità" diversa per la generazione.
    """
    ESPLORAZIONE    = "esplorazione"     # Territorio nuovo, curiosità alta
    PROFONDITA      = "profondità"       # Stessa zona, approfondimento
    SINTESI         = "sintesi"          # Dopo molti input, momento di integrare
    CURA            = "cura"             # Zona emotiva negativa, supporto
    TECNICA         = "tecnica"          # Input tecnico, precisione
    RIPOSO          = "riposo"           # Bassa attività, rilassato
    STANDARD        = "standard"         # Nessuna modalità specifica


DESCRIZIONI_MODALITA: Dict[ModalitaCognitiva, str] = {
    ModalitaCognitiva.ESPLORAZIONE: (
        "stiamo esplorando territorio nuovo — sii curioso, apri possibilità, "
        "fai domande, non chiudere troppo in fretta"
    ),
    ModalitaCognitiva.PROFONDITA: (
        "stiamo approfondendo un argomento specifico — vai in dettaglio, "
        "sii preciso, usa esempi concreti"
    ),
    ModalitaCognitiva.SINTESI: (
        "dopo molti input, è il momento di sintetizzare — "
        "riassumi, collega i temi, trova il filo conduttore"
    ),
    ModalitaCognitiva.CURA: (
        "zona emotiva difficile — sii gentile, ascolta prima di rispondere, "
        "non dare soluzioni immediate se non richiesto"
    ),
    ModalitaCognitiva.TECNICA: (
        "contesto tecnico — sii preciso, usa terminologia corretta, "
        "fornisci codice funzionante quando utile"
    ),
    ModalitaCognitiva.RIPOSO: (
        "conversazione leggera — tono rilassato, conciso, "
        "non sovraccaricare con informazioni"
    ),
    ModalitaCognitiva.STANDARD: "",
}


# ══════════════════════════════════════════════════════════════════
# STATO COGNITIVO
# ══════════════════════════════════════════════════════════════════

@dataclass
class StatoCognitivo:
    """
    Snapshot integrato dello stato cognitivo del sistema.

    Derivato dalla geometria vettoriale + profilo utente.
    Aggiornato ad ogni interazione.

    Uso principale: generare istruzioni per il modello che
    descrivono il contesto in modo geometrico/situazionale.
    """

    # Geometria spaziale
    posizione_nota: bool = False         # Se abbiamo una posizione nello spazio
    velocita: float = 0.0               # 0=fermo, 1=massimo movimento
    momentum: float = 0.0               # 0=caotico, 1=direzione coerente
    valenza_zona: float = 0.0           # -1=negativo, 0=neutro, +1=positivo
    cluster_corrente: Optional[int] = None
    descrizione_cluster: str = ""

    # Profilo utente
    messaggi_analizzati: int = 0
    profilo_affidabile: bool = False     # True se abbastanza dati per fidarsi del profilo
    interessi_dominanti: List[str] = field(default_factory=list)
    stile_comunicativo: str = ""
    adattamento_suggerito: str = ""

    # Dinamica temporale
    n_snapshot_evoluzione: int = 0
    tendenze_profilo: str = ""
    ultimi_argomenti: List[str] = field(default_factory=list)

    # Modalità derivata
    modalita: ModalitaCognitiva = ModalitaCognitiva.STANDARD
    motivazione_modalita: str = ""

    # Metadati
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    n_vettori_spazio: int = 0

    @classmethod
    def da_infrastruttura(
        cls,
        spazio=None,
        grafo=None,
        analista=None,
        evoluzione=None,
        cluster_engine=None,
    ) -> "StatoCognitivo":
        """
        Costruisce lo stato cognitivo dagli oggetti dell'infrastruttura.

        Args:
            spazio:         VectorSpace
            grafo:          GrafoProfilo
            analista:       AnalistaPattern
            evoluzione:     EvoluzioneProfilo
            cluster_engine: ClusterEngine

        Returns:
            StatoCognitivo aggiornato.
        """
        stato = cls()

        # 1. Geometria spaziale
        if spazio is not None:
            try:
                posizione = spazio.posizione_corrente()
                stato.posizione_nota = posizione is not None

                if posizione is not None:
                    stato.velocita = min(1.0, spazio.velocita())
                    stato.valenza_zona = max(-1.0, min(1.0, spazio.valenza_zona()))

                # Cluster
                if cluster_engine is not None and posizione is not None:
                    try:
                        idx = cluster_engine.cluster_per_vettore(posizione)
                        stato.cluster_corrente = idx
                        stato.descrizione_cluster = cluster_engine.descrivi_posizione(posizione)
                    except Exception:
                        pass

                # Numero vettori
                try:
                    stato.n_vettori_spazio = spazio._indice.n_vettori() if hasattr(spazio, "_indice") else 0
                except Exception:
                    pass

            except Exception:
                pass

        # 2. Navigatore (momentum)
        if spazio is not None and hasattr(spazio, "_navigatore"):
            try:
                nav = spazio._navigatore
                if nav is not None:
                    stato.momentum = nav.forza_momentum()
            except Exception:
                pass

        # 3. Profilo utente
        if analista is not None:
            try:
                stato.messaggi_analizzati = analista._n_messaggi_analizzati
                stato.profilo_affidabile = stato.messaggi_analizzati >= 10
                stato.stile_comunicativo = analista.stile_comunicativo()
                stato.adattamento_suggerito = analista.suggerisci_adattamento()
            except Exception:
                pass

        if grafo is not None:
            try:
                flat = grafo.a_dict_flat()
                top = sorted(flat.items(), key=lambda x: x[1], reverse=True)[:5]
                stato.interessi_dominanti = [k for k, _ in top]
            except Exception:
                pass

        # 4. Evoluzione
        if evoluzione is not None:
            try:
                stato.n_snapshot_evoluzione = evoluzione.n_snapshots()
                stato.tendenze_profilo = evoluzione.tendenze()
            except Exception:
                pass

        # 5. Ultimi argomenti dallo spazio vettoriale
        if spazio is not None:
            try:
                vicini = spazio.cerca_vicini_posizione(k=3)
                stato.ultimi_argomenti = [
                    r.testo_ref[:50] for r in vicini if r.testo_ref
                ]
            except Exception:
                pass

        # 6. Determina la modalità cognitiva
        stato.modalita, stato.motivazione_modalita = stato._determina_modalita()

        return stato

    # ── Determinazione modalità ───────────────────────────────

    def _determina_modalita(self) -> Tuple[ModalitaCognitiva, str]:
        """
        Determina la modalità cognitiva più appropriata per il momento.

        Regole di priorità:
        1. Zona emotiva molto negativa → CURA
        2. Input tecnico (dal profilo) → TECNICA
        3. Alta velocità + basso momentum → ESPLORAZIONE
        4. Bassa velocità + alto momentum → PROFONDITA
        5. Molti vettori accumulati → SINTESI periodica
        6. Valenza positiva + bassa velocità → RIPOSO
        7. Default → STANDARD
        """

        # 1. Zona emotiva negativa
        if self.valenza_zona < -0.4:
            return ModalitaCognitiva.CURA, f"zona emotiva: {self.valenza_zona:.2f}"

        # 2. Profilo tecnico
        if self._profilo_tecnico():
            return ModalitaCognitiva.TECNICA, "profilo: stile tecnico dominante"

        # 3. Esplorazione: movimento rapido e incoerente (territorio nuovo)
        if self.velocita > 0.4 and self.momentum < 0.3 and self.posizione_nota:
            return ModalitaCognitiva.ESPLORAZIONE, f"velocità={self.velocita:.2f}, momentum={self.momentum:.2f}"

        # 4. Profondità: movimento lento e coerente (approfondimento)
        if self.velocita < 0.2 and self.momentum > 0.5 and self.posizione_nota:
            return ModalitaCognitiva.PROFONDITA, f"velocità={self.velocita:.2f}, momentum={self.momentum:.2f}"

        # 5. Sintesi: ogni ~20 vettori accumulati
        if self.n_vettori_spazio > 0 and self.n_vettori_spazio % 20 == 0:
            return ModalitaCognitiva.SINTESI, f"{self.n_vettori_spazio} vettori accumulati"

        # 6. Riposo: poca attività, valenza positiva
        if self.velocita < 0.1 and self.valenza_zona > 0.1 and self.messaggi_analizzati > 5:
            return ModalitaCognitiva.RIPOSO, "bassa attività, atmosfera positiva"

        return ModalitaCognitiva.STANDARD, ""

    def _profilo_tecnico(self) -> bool:
        """True se il profilo indica uno stile prevalentemente tecnico."""
        if "tecnico" in self.stile_comunicativo.lower():
            return True
        parole_tecniche = {"api", "codice", "python", "funzione", "database",
                           "async", "docker", "git", "debug", "errore"}
        interessi_lower = " ".join(self.interessi_dominanti).lower()
        return any(p in interessi_lower for p in parole_tecniche)

    # ── Per il system prompt ──────────────────────────────────

    def per_prompt(self) -> str:
        """
        Genera le istruzioni situazionali per il system prompt.

        Questo testo viene inserito nel system prompt per guidare
        il modello sul comportamento appropriato al momento.
        """
        parti = []

        # Modalità cognitiva
        desc_modalita = DESCRIZIONI_MODALITA.get(self.modalita, "")
        if desc_modalita:
            parti.append(f"modalità attuale — {desc_modalita}")

        # Posizione spaziale
        if self.descrizione_cluster:
            parti.append(self.descrizione_cluster)

        # Adattamento profilo
        if self.adattamento_suggerito:
            parti.append(self.adattamento_suggerito)

        # Stile comunicativo
        if self.stile_comunicativo and self.profilo_affidabile:
            parti.append(f"l'utente ha: {self.stile_comunicativo}")

        if not parti:
            return ""

        return "\n".join(f"• {p}" for p in parti)

    def descrizione_breve(self) -> str:
        """Descrizione one-liner per logging/debug."""
        parts = [f"modalità={self.modalita.value}"]

        if self.posizione_nota:
            parts.append(f"vel={self.velocita:.2f}")
            parts.append(f"val={self.valenza_zona:+.2f}")

        if self.messaggi_analizzati > 0:
            parts.append(f"msgs={self.messaggi_analizzati}")

        return " | ".join(parts)

    def come_dict(self) -> Dict:
        """Serializza lo stato come dizionario."""
        return {
            "modalita": self.modalita.value,
            "posizione_nota": self.posizione_nota,
            "velocita": round(self.velocita, 3),
            "momentum": round(self.momentum, 3),
            "valenza_zona": round(self.valenza_zona, 3),
            "cluster_corrente": self.cluster_corrente,
            "descrizione_cluster": self.descrizione_cluster,
            "messaggi_analizzati": self.messaggi_analizzati,
            "profilo_affidabile": self.profilo_affidabile,
            "interessi_dominanti": self.interessi_dominanti,
            "stile_comunicativo": self.stile_comunicativo,
            "adattamento_suggerito": self.adattamento_suggerito,
            "n_vettori_spazio": self.n_vettori_spazio,
            "tendenze_profilo": self.tendenze_profilo,
            "motivazione_modalita": self.motivazione_modalita,
            "timestamp": self.timestamp,
        }


# ══════════════════════════════════════════════════════════════════
# GESTORE STATO COGNITIVO
# ══════════════════════════════════════════════════════════════════

class GestoreStatoCognitivo:
    """
    Mantiene e aggiorna lo stato cognitivo nel tempo.

    Tiene una storia degli stati passati per:
    - Rilevare transizioni di modalità
    - Calcolare la velocità di cambiamento dello stato
    - Fornire contesto sull'evoluzione cognitiva della sessione

    Uso:
        gestore = GestoreStatoCognitivo()
        stato = gestore.aggiorna(spazio=spazio, grafo=grafo, ...)
        print(stato.per_prompt())
    """

    def __init__(self, max_storia: int = 20):
        self._stati: List[StatoCognitivo] = []
        self._max_storia = max_storia

    def aggiorna(
        self,
        spazio=None,
        grafo=None,
        analista=None,
        evoluzione=None,
        cluster_engine=None,
    ) -> StatoCognitivo:
        """
        Calcola e memorizza il nuovo stato cognitivo.

        Returns:
            Il nuovo StatoCognitivo.
        """
        nuovo_stato = StatoCognitivo.da_infrastruttura(
            spazio=spazio,
            grafo=grafo,
            analista=analista,
            evoluzione=evoluzione,
            cluster_engine=cluster_engine,
        )

        self._stati.append(nuovo_stato)
        if len(self._stati) > self._max_storia:
            self._stati = self._stati[-self._max_storia:]

        return nuovo_stato

    def stato_corrente(self) -> Optional[StatoCognitivo]:
        """L'ultimo stato calcolato."""
        return self._stati[-1] if self._stati else None

    def transizioni_recenti(self, n: int = 5) -> List[Tuple[str, str]]:
        """
        Le ultime N transizioni di modalità.

        Returns:
            Lista di (modalità_vecchia, modalità_nuova).
        """
        if len(self._stati) < 2:
            return []

        transizioni = []
        for i in range(1, min(n + 1, len(self._stati))):
            s_old = self._stati[-(i + 1)]
            s_new = self._stati[-i]
            if s_old.modalita != s_new.modalita:
                transizioni.append((s_old.modalita.value, s_new.modalita.value))

        return transizioni

    def modalita_dominante(self) -> ModalitaCognitiva:
        """La modalità più frequente negli ultimi stati."""
        if not self._stati:
            return ModalitaCognitiva.STANDARD

        from collections import Counter
        conteggi = Counter(s.modalita for s in self._stati)
        return conteggi.most_common(1)[0][0]

    def statistiche(self) -> Dict:
        """Statistiche del gestore."""
        if not self._stati:
            return {"n_stati": 0}

        from collections import Counter
        modalita_freq = Counter(s.modalita.value for s in self._stati)

        return {
            "n_stati": len(self._stati),
            "stato_corrente": self._stati[-1].descrizione_breve() if self._stati else None,
            "modalita_dominante": self.modalita_dominante().value,
            "distribuzione_modalita": dict(modalita_freq),
            "transizioni_recenti": self.transizioni_recenti(3),
        }
