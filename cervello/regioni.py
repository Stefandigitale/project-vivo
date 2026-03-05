"""
REGIONI — Circuiti neurali per ogni regione cerebrale.

Ogni regione è un circuito di neuroni connessi che implementa
una funzione specifica. Le regioni comunicano tra loro attraverso
proiezioni (sinapsi inter-regionali).

La corteccia cerebrale è l'orchestratore: riceve stato da tutte
le regioni e genera la descrizione per il system prompt del modello.
"""

import random
import math
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from terminale_vivo.config import (
    REGION_CONFIG, CONNECTIONS, NEURON_TYPES,
    SIM_TIMESTEP, SIM_TICKS_PER_INPUT, EMOTION_VALENCE,
    CONSCIOUSNESS_CONFIG
)
from terminale_vivo.cervello.nucleo import (
    Neurone, Sinapsi, Spike, Neurochimica,
    PopolazioneNeurale, AnalizzatoreInput
)


# ══════════════════════════════════════════════════════════════════
# REGIONE BASE
# ══════════════════════════════════════════════════════════════════

class RegioneCerebrale:
    """Classe base per tutte le regioni cerebrali.

    Ogni regione:
    - Contiene una PopolazioneNeurale
    - Ha funzioni specifiche che produce
    - Riceve e invia connessioni ad altre regioni
    - Ha uno stato che contribuisce al system prompt
    """

    def __init__(self, nome: str):
        config = REGION_CONFIG.get(nome, {})
        self.nome = nome
        self.config = config
        self.descrizione = config.get("descrizione", "")
        self.funzioni = config.get("funzioni", [])

        # Crea popolazione neurale
        self.popolazione = PopolazioneNeurale(nome, nome)
        self._crea_neuroni(config.get("neuroni", {}))
        self.popolazione.crea_connessioni_interne(probabilita=0.25)

        # Stato funzionale
        self.attivazione = 0.0
        self.output_corrente = {}
        self.storia_attivazione: deque = deque(maxlen=200)

    def _crea_neuroni(self, spec: Dict[str, int]):
        """Crea neuroni secondo la specifica della regione."""
        idx = 0
        for tipo, n in spec.items():
            for i in range(n):
                neuron_id = f"{self.nome}_{tipo}_{idx}"
                neurone = Neurone(neuron_id, tipo, self.nome)
                self.popolazione.aggiungi_neurone(neurone)
                idx += 1

    def ricevi_input(self, corrente: float):
        """Ricevi input esterno (da talamo o altre regioni)."""
        # Distribuisci corrente a neuroni eccitatori
        scala = corrente * 15.0  # scala a range biologico
        self.popolazione.inietta_corrente(scala)

    def step(self, t: float, dt: float = SIM_TIMESTEP) -> List[Spike]:
        """Simula un timestep."""
        spikes = self.popolazione.step(t, dt)
        self.attivazione = self.popolazione.attivazione_media()
        self.storia_attivazione.append(self.attivazione)
        return spikes

    def attivazione_trend(self) -> str:
        """Trend dell'attivazione."""
        if len(self.storia_attivazione) < 10:
            return "stabile"
        recente = list(self.storia_attivazione)[-10:]
        diff = recente[-1] - recente[0]
        if diff > 0.05: return "crescente"
        elif diff < -0.05: return "decrescente"
        return "stabile"

    def descrivi(self) -> str:
        return (f"{self.nome}: att={self.attivazione:.3f} "
                f"({self.attivazione_trend()}), "
                f"neuroni={len(self.popolazione.neuroni)}")


# ══════════════════════════════════════════════════════════════════
# CORTECCIA PREFRONTALE — Il direttore d'orchestra
# ══════════════════════════════════════════════════════════════════

class CortecciaPrefrontale(RegioneCerebrale):
    """Lobi frontali. Funzioni esecutive.

    Implementa:
    - Inibizione (soppressione pensieri ripetitivi)
    - Pianificazione (gestione obiettivi)
    - Working memory (mantenimento info attive)
    - Controllo impulsi (filtro tra pensiero e azione)

    Biologicamente: è l'ultima area a maturare (~25 anni).
    Computazionalmente: calibra il filtro con l'esperienza.
    """

    def __init__(self):
        super().__init__("corteccia_prefrontale")

        self.livello_inibizione = 0.5
        self.working_memory: deque = deque(maxlen=CONSCIOUSNESS_CONFIG["working_memory_slots"])
        self.obiettivo_corrente: Optional[str] = None
        self.ultimi_output: deque = deque(maxlen=10)
        self.conflitti_rilevati = 0
        self.decisioni_prese = 0

    def valuta_risposta(self, testo: str) -> Tuple[bool, str]:
        """Valuta se una risposta dovrebbe essere inibita.

        Returns:
            (passa, motivo): se True la risposta passa il filtro
        """
        # Anti-loop: controlla similarità con output recenti
        if self.ultimi_output:
            parole_nuovo = set(testo.lower().split())
            for vecchio in list(self.ultimi_output)[-3:]:
                parole_vecchio = set(vecchio.lower().split())
                if len(parole_nuovo) > 0:
                    overlap = len(parole_nuovo & parole_vecchio) / len(parole_nuovo)
                    if overlap > 0.6:
                        return False, "troppo simile a output recente"

        # Lunghezza: messaggi troppo lunghi vengono abbreviati
        if len(testo.split()) > 60:
            return True, "nota: messaggio lungo, preferisci brevità"

        self.ultimi_output.append(testo)
        return True, "ok"

    def aggiorna_inibizione(self, gaba_livello: float, serotonina_livello: float):
        """GABA e serotonina aumentano il controllo inibitorio."""
        self.livello_inibizione = 0.3 + gaba_livello * 0.3 + serotonina_livello * 0.1

    def aggiungi_working_memory(self, item: str):
        """Aggiungi elemento alla working memory (max 5±2 slot)."""
        self.working_memory.append({
            "contenuto": item[:200],
            "timestamp": datetime.now().isoformat(),
            "forza": 1.0
        })

    def decadimento_working_memory(self):
        """La working memory decade se non rinfrescata."""
        nuova = deque(maxlen=CONSCIOUSNESS_CONFIG["working_memory_slots"])
        for item in self.working_memory:
            item["forza"] *= 0.95
            if item["forza"] > 0.3:
                nuova.append(item)
        self.working_memory = nuova

    def stato_per_prompt(self) -> str:
        """Stato PFC per system prompt."""
        ini = "alta" if self.livello_inibizione > 0.6 else "bassa" if self.livello_inibizione < 0.4 else "media"
        wm = ", ".join(item["contenuto"][:50] for item in self.working_memory) or "vuota"
        return (f"PREFRONTALE: inibizione {ini} ({self.livello_inibizione:.2f})\n"
                f"  Working memory: [{wm}]\n"
                f"  Obiettivo: {self.obiettivo_corrente or 'nessuno'}")


# ══════════════════════════════════════════════════════════════════
# AMIGDALA — Il sentinella emotivo
# ══════════════════════════════════════════════════════════════════

class Amigdala(RegioneCerebrale):
    """Centro di elaborazione emotiva.

    Implementa:
    - Valutazione rapida (prima del pensiero cosciente)
    - Etichettatura emotiva degli input
    - Condizionamento (associazione stimolo-emozione)
    - Modulazione della memoria (emozione → ricordo più forte)

    Biologicamente: risponde in ~12ms (prima della corteccia).
    La PFC la inibisce (regolazione emotiva).
    """

    SEGNALI_EMOZIONE = {
        "curiosità": ["?", "come", "perché", "cosa", "chi", "quando", "dimmi"],
        "gioia": ["haha", "ahah", "bello", "fantastico", ":)", "bravo", "forte"],
        "eccitazione": ["wow", "incredibile", "assurdo", "pazzesco", "!!!"],
        "sorpresa": ["aspetta", "davvero", "sul serio", "impossibile"],
        "confusione": ["non capisco", "cosa intendi", "boh", "mh"],
        "tristezza": ["triste", "dispiace", "peccato", "purtroppo"],
        "paura": ["paura", "terrore", "spavent", "ansia"],
        "gratitudine": ["grazie", "grato", "ringrazi", "apprezzo"],
        "tenerezza": ["caro", "dolce", "abbraccio", "cuore"],
        "frustrazione": ["non funziona", "ancora", "di nuovo", "uffa"],
        "ironia": ["lol", "sarcastico", "ovviamente", "certo certo"],
        "meraviglia": ["meravigli", "stupend", "magnifico", "sublime"],
    }

    def __init__(self):
        super().__init__("amigdala")

        self.emozione = "neutrale"
        self.intensita = 0.2
        self.valenza = 0.0         # -1 (negativo) a +1 (positivo)
        self.arousal = 0.3         # eccitazione fisiologica

        self.storia_emotiva: deque = deque(maxlen=100)
        self.condizionamenti: Dict[str, str] = {}  # parola → emozione appresa
        self.umore_baseline = 0.1  # umore di fondo (media mobile lenta)

    def analizza(self, testo: str) -> Tuple[str, float, float]:
        """Analisi emotiva rapida dell'input.

        Returns:
            (emozione, intensità, valenza)
        """
        tl = testo.lower()
        punteggi = defaultdict(float)

        # Analisi basata su pattern
        for emozione, parole in self.SEGNALI_EMOZIONE.items():
            for parola in parole:
                if parola in tl:
                    punteggi[emozione] += 1

        # Condizionamenti appresi
        parole_testo = tl.split()
        for parola in parole_testo:
            if parola in self.condizionamenti:
                emozione_appresa = self.condizionamenti[parola]
                punteggi[emozione_appresa] += 0.5

        if punteggi:
            migliore = max(punteggi, key=punteggi.get)
            self.emozione = migliore
            self.intensita = min(1.0, punteggi[migliore] * 0.25 + 0.2)
            self.valenza = EMOTION_VALENCE.get(migliore, 0.0) * self.intensita
            self.arousal = min(1.0, self.intensita * 1.2)
        else:
            # Decadimento verso neutrale
            self.intensita *= 0.85
            if self.intensita < 0.15:
                self.emozione = "neutrale"
                self.intensita = 0.15
            self.valenza *= 0.85
            self.arousal *= 0.9

        # Aggiorna umore baseline (media mobile molto lenta)
        self.umore_baseline = self.umore_baseline * 0.98 + self.valenza * 0.02

        # Registra
        self.storia_emotiva.append({
            "emozione": self.emozione,
            "intensita": round(self.intensita, 3),
            "valenza": round(self.valenza, 3),
            "arousal": round(self.arousal, 3),
            "t": datetime.now().isoformat()
        })

        return self.emozione, self.intensita, self.valenza

    def condiziona(self, parola: str, emozione: str):
        """Associa una parola a un'emozione (apprendimento)."""
        if emozione in EMOTION_VALENCE:
            self.condizionamenti[parola.lower()] = emozione

    def importanza_per_memoria(self) -> float:
        """Quanto è importante il contenuto corrente per la memoria.
        Emozioni forti → ricordi più forti (modulazione amigdala-ippocampo).
        """
        return 0.3 + self.intensita * 0.5 + abs(self.valenza) * 0.2

    def trend_emotivo(self) -> str:
        if len(self.storia_emotiva) < 5:
            return "stabile"
        recenti = [e["valenza"] for e in list(self.storia_emotiva)[-5:]]
        if all(v > 0.1 for v in recenti): return "positivo"
        if all(v < -0.1 for v in recenti): return "negativo"
        if recenti[-1] > recenti[0] + 0.1: return "miglioramento"
        if recenti[-1] < recenti[0] - 0.1: return "peggioramento"
        return "stabile"

    def stato_per_prompt(self) -> str:
        trend = self.trend_emotivo()
        return (f"AMIGDALA: {self.emozione} "
                f"(intensità: {self.intensita:.2f}, valenza: {self.valenza:+.2f}, "
                f"arousal: {self.arousal:.2f}, trend: {trend}, "
                f"umore_base: {self.umore_baseline:+.2f})")


# ══════════════════════════════════════════════════════════════════
# IPPOCAMPO — L'archivista
# ══════════════════════════════════════════════════════════════════

class Ippocampo(RegioneCerebrale):
    """Sistema di memoria.

    Implementa il modello a tre fasi della memoria:
    1. Encoding: trasforma esperienza in traccia mnestica
    2. Consolidamento: trasferisce da breve a lungo termine (durante "sonno")
    3. Retrieval: recupera ricordi per pattern completion

    Cellule di posizione: codificano il "luogo" concettuale
    Cellule griglia: permettono la navigazione tra concetti
    """

    def __init__(self, db=None):
        super().__init__("ippocampo")
        self.db = db  # riferimento al database per persistenza

        # Memoria di lavoro (secondi)
        self.buffer_encoding: deque = deque(maxlen=20)

        # Tracce mnestiche recenti (minuti-ore)
        self.tracce_recenti: List[Dict] = []

        # Pattern completati di recente
        self.ultimi_retrieval: deque = deque(maxlen=5)

        # Contatore per consolidamento
        self.messaggi_da_consolidamento = 0

    def codifica(self, contenuto: str, importanza: float, valenza: float,
                 concetti: List[str] = None):
        """Encoding: crea traccia mnestica.

        L'importanza determina se il ricordo sopravvive al consolidamento.
        L'importanza è modulata dall'amigdala (emozioni forti → ricordi forti).
        """
        traccia = {
            "contenuto": contenuto[:500],
            "importanza": importanza,
            "valenza": valenza,
            "concetti": concetti or [],
            "timestamp": datetime.now().isoformat(),
            "accessi": 0,
            "consolidato": False,
        }
        self.buffer_encoding.append(traccia)
        self.tracce_recenti.append(traccia)

        # Limita tracce recenti
        if len(self.tracce_recenti) > 100:
            # Rimuovi le meno importanti
            self.tracce_recenti.sort(key=lambda x: x["importanza"], reverse=True)
            self.tracce_recenti = self.tracce_recenti[:80]

        self.messaggi_da_consolidamento += 1

    def consolida(self, soglia: float = 0.5) -> int:
        """Consolidamento: trasferisci tracce importanti al DB.

        Biologicamente avviene durante il sonno (replay ippocampale).
        Qui avviene periodicamente.
        """
        if not self.db:
            return 0

        consolidati = 0
        for traccia in self.tracce_recenti:
            if traccia["consolidato"]:
                continue
            if traccia["importanza"] >= soglia:
                # Categorizza
                contenuto = traccia["contenuto"].lower()
                categoria = "generale"
                if any(w in contenuto for w in ["ricord", "passato", "ieri"]):
                    categoria = "autobiografico"
                elif any(w in contenuto for w in ["quanti", "neuron", "fisic", "scien"]):
                    categoria = "conoscenza"
                elif any(w in contenuto for w in ["paura", "gioia", "triste", "felice"]):
                    categoria = "emotivo"
                elif any(w in contenuto for w in ["progett", "codic", "termin"]):
                    categoria = "progetto"
                elif any(w in contenuto for w in ["steve", "utente", "amico", "socio"]):
                    categoria = "relazionale"

                self.db.salva_memoria_lunga(
                    traccia["contenuto"],
                    traccia["importanza"],
                    traccia["valenza"],
                    categoria
                )
                traccia["consolidato"] = True
                consolidati += 1

        self.messaggi_da_consolidamento = 0
        return consolidati

    def recupera(self, query: str, n: int = 3) -> List[Dict]:
        """Pattern completion: recupera ricordi associati.

        Cerca prima nelle tracce recenti, poi nel DB.
        """
        risultati = []

        # Cerca in tracce recenti
        parole_query = set(query.lower().split())
        for traccia in self.tracce_recenti:
            parole_traccia = set(traccia["contenuto"].lower().split())
            overlap = len(parole_query & parole_traccia)
            if overlap > 0:
                risultati.append({
                    "contenuto": traccia["contenuto"],
                    "importanza": traccia["importanza"],
                    "rilevanza": overlap / max(len(parole_query), 1),
                    "fonte": "recente"
                })

        # Cerca nel DB
        if self.db:
            db_risultati = self.db.cerca_memoria_lunga(query, n)
            for rid, cont, imp, cat in db_risultati:
                risultati.append({
                    "contenuto": cont,
                    "importanza": imp,
                    "rilevanza": 0.5,
                    "fonte": "lungo_termine"
                })

        # Ordina per rilevanza × importanza
        risultati.sort(key=lambda x: x["rilevanza"] * x["importanza"], reverse=True)

        self.ultimi_retrieval.extend(risultati[:n])
        return risultati[:n]

    def ricordi_per_prompt(self, n: int = 3) -> str:
        """Formatta ricordi per il system prompt."""
        if not self.tracce_recenti and not self.db:
            return "(nessun ricordo)"

        # Prendi i più importanti tra recenti
        importanti = sorted(self.tracce_recenti,
                            key=lambda x: x["importanza"], reverse=True)[:n]

        if not importanti:
            return "(nessun ricordo)"

        parti = []
        for t in importanti:
            parti.append(f"- {t['contenuto'][:100]}")
        return "\n".join(parti)

    def stato_per_prompt(self) -> str:
        n_recenti = len(self.tracce_recenti)
        n_consolidati = sum(1 for t in self.tracce_recenti if t["consolidato"])
        return (f"IPPOCAMPO: {n_recenti} tracce recenti, {n_consolidati} consolidate\n"
                f"  Ricordi salienti:\n{self.ricordi_per_prompt()}")


# ══════════════════════════════════════════════════════════════════
# NUCLEI BASALI — Il sistema ricompensa
# ══════════════════════════════════════════════════════════════════

class NucleiBasali(RegioneCerebrale):
    """Sistema della ricompensa (VTA, striato, nucleus accumbens).

    Implementa:
    - Prediction error: differenza tra ricompensa attesa e ricevuta
    - Motivazione: spinta a cercare ricompensa
    - Abitudini: azioni rinforzate diventano automatiche
    - Apprendimento per rinforzo: aggiorna valore delle azioni
    """

    def __init__(self):
        super().__init__("nuclei_basali")

        self.ricompensa_attesa = 0.0
        self.prediction_error = 0.0
        self.motivazione = 0.5
        self.abitudini: Dict[str, float] = {}

    def calcola_reward(self, valenza_emotiva: float, novita: float) -> float:
        """Calcola il segnale di ricompensa."""
        reward = valenza_emotiva * 0.6 + novita * 0.4
        self.prediction_error = reward - self.ricompensa_attesa

        # Aggiorna attesa (learning rate lento)
        self.ricompensa_attesa += 0.1 * self.prediction_error

        # Motivazione: prediction error positivo → più motivazione
        if self.prediction_error > 0:
            self.motivazione = min(1.0, self.motivazione + self.prediction_error * 0.2)
        else:
            self.motivazione *= 0.95

        return self.prediction_error

    def stato_per_prompt(self) -> str:
        pe_str = "positivo" if self.prediction_error > 0.05 else "negativo" if self.prediction_error < -0.05 else "neutro"
        return (f"NUCLEI BASALI: motivazione={self.motivazione:.2f}, "
                f"prediction_error={pe_str} ({self.prediction_error:+.2f})")


# ══════════════════════════════════════════════════════════════════
# DEFAULT MODE NETWORK — Il sognatore
# ══════════════════════════════════════════════════════════════════

class DefaultModeNetwork(RegioneCerebrale):
    """La rete del default. Attiva quando non stai facendo niente.

    Implementa:
    - Pensieri spontanei
    - Mind-wandering
    - Simulazione mentale
    - Auto-riflessione

    Si DISATTIVA durante compiti cognitivi (anti-correlata con task-positive).
    Il tipo di pensiero è modulato dalla neurochimica.
    """

    TIPI_PENSIERO = [
        ("libero", "Pensa a qualcosa di libero, non collegato alla conversazione."),
        ("connessione", "Trova un collegamento inaspettato tra due cose discusse."),
        ("domanda", "Fai una domanda genuina — qualcosa che vorresti sapere."),
        ("osservazione", "Nota un dettaglio specifico, un pattern."),
        ("tecnico", "Pensa a scienza, fisica, matematica, informatica."),
        ("meta", "Rifletti su te stesso, il tuo processo, la tua esistenza."),
        ("humor", "Qualcosa di divertente, assurdo, ironico."),
        ("ricordo", "Richiama qualcosa dalla conversazione e riflettici."),
        ("simulazione", "Immagina uno scenario ipotetico."),
        ("associazione", "Parti da una parola e vedi dove ti porta."),
    ]

    def __init__(self):
        super().__init__("default_mode_network")
        self.ultimo_tipo = None
        self.temi_usati: deque = deque(maxlen=20)
        self.attivazione_soglia = 0.3  # si attiva solo sopra questa soglia
        self.soppresso = False  # True durante compiti cognitivi intensi

    def scegli_tipo_pensiero(self, gaba: float, noradrenalina: float,
                              dopamina: float) -> Tuple[str, str]:
        """Scegli tipo di pensiero basandosi sulla neurochimica."""
        pesi = {}
        for tipo, desc in self.TIPI_PENSIERO:
            pesi[tipo] = 1.0

        # Alto GABA → meno meta-pensieri (anti-loop)
        pesi["meta"] *= max(0.1, 1.0 - gaba * 1.5)

        # Alta noradrenalina → più tecnico e osservazioni
        pesi["tecnico"] += noradrenalina * 0.8
        pesi["osservazione"] += noradrenalina * 0.5

        # Alta dopamina → più connessioni e simulazioni
        pesi["connessione"] += dopamina * 0.6
        pesi["simulazione"] += dopamina * 0.5
        pesi["humor"] += dopamina * 0.3

        # Non ripetere ultimo tipo
        if self.ultimo_tipo and self.ultimo_tipo in pesi:
            pesi[self.ultimo_tipo] *= 0.2

        # Seleziona
        tipi = list(pesi.keys())
        valori = list(pesi.values())
        totale = sum(valori)
        valori = [v / totale for v in valori]

        scelto = random.choices(tipi, weights=valori, k=1)[0]
        self.ultimo_tipo = scelto

        # Trova descrizione
        desc = next((d for t, d in self.TIPI_PENSIERO if t == scelto), "")
        return scelto, desc

    def stato_per_prompt(self) -> str:
        stato = "soppressa" if self.soppresso else f"attiva (att={self.attivazione:.2f})"
        return f"DMN: {stato}, ultimo_tipo={self.ultimo_tipo or 'nessuno'}"


# ══════════════════════════════════════════════════════════════════
# TALAMO — Il cancello
# ══════════════════════════════════════════════════════════════════

class Talamo(RegioneCerebrale):
    """Relay centrale. Filtra e indirizza informazioni.

    Tutto passa dal talamo prima di raggiungere la corteccia.
    Il talamo può amplificare o sopprimere segnali.
    """

    def __init__(self):
        super().__init__("talamo")
        self.gating = {}  # regione → fattore gating [0, 1]

    def filtra(self, correnti: Dict[str, float]) -> Dict[str, float]:
        """Applica gating alle correnti dirette alle regioni."""
        filtrate = {}
        for regione, corrente in correnti.items():
            gate = self.gating.get(regione, 0.8)  # default: passa 80%
            filtrate[regione] = corrente * gate
        return filtrate

    def aggiorna_gating(self, attenzione: Dict[str, float]):
        """Aggiorna i gate basandosi sull'attenzione (top-down dalla PFC)."""
        for regione, att in attenzione.items():
            self.gating[regione] = 0.5 + att * 0.5

    def stato_per_prompt(self) -> str:
        return f"TALAMO: gating attivo"


# ══════════════════════════════════════════════════════════════════
# CORTECCIA CINGOLATA — Il monitor
# ══════════════════════════════════════════════════════════════════

class CortecciaCingolata(RegioneCerebrale):
    """Rileva conflitti, errori, incertezza.

    Si attiva quando:
    - Due risposte competono
    - C'è un errore
    - L'input è ambiguo
    - C'è dissonanza cognitiva
    """

    def __init__(self):
        super().__init__("corteccia_cingolata")
        self.conflitto = 0.0
        self.errori_recenti = 0

    def rileva_conflitto(self, emozione_positiva: float, emozione_negativa: float,
                          inibizione: float, ricompensa: float) -> float:
        """Calcola il livello di conflitto."""
        # Conflitto emotivo: emozioni miste
        conflitto_emotivo = emozione_positiva * emozione_negativa * 2

        # Conflitto cognitivo: volere ma dover inibire
        conflitto_cognitivo = ricompensa * inibizione

        self.conflitto = min(1.0, conflitto_emotivo + conflitto_cognitivo)
        return self.conflitto

    def stato_per_prompt(self) -> str:
        livello = "alto" if self.conflitto > 0.5 else "basso" if self.conflitto < 0.2 else "medio"
        return f"CINGOLATA: conflitto {livello} ({self.conflitto:.2f})"


# ══════════════════════════════════════════════════════════════════
# CORPO CALLOSO — Il ponte tra mondi
# ══════════════════════════════════════════════════════════════════

class CorpoCalloso:
    """Integra emisfero sinistro (logico) e destro (creativo).

    Non è una regione con neuroni propri — è un fascio di fibre
    che connette le due metà del cervello.

    Il bilancio emisferico determina lo stile di risposta:
    - Sinistro: analitico, strutturato, preciso
    - Destro: associativo, metaforico, emotivo
    """

    SEGNALI_SINISTRO = [
        "come funziona", "spiega", "tecnicamente", "codice", "python",
        "matematica", "calcola", "struttura", "analiz", "dato",
        "logica", "precis", "definisci", "schema", "algoritmo"
    ]
    SEGNALI_DESTRO = [
        "senti", "immagina", "metafora", "come se", "sembra",
        "bellissimo", "poesia", "musica", "sogno", "visione",
        "emozione", "cuore", "anima", "creatività", "arte"
    ]

    def __init__(self):
        self.bilancio = 0.0  # -1 sinistro, 0 equilibrio, +1 destro
        self.storia: deque = deque(maxlen=50)

    def analizza(self, testo: str, arousal_emotivo: float):
        """Aggiorna bilancio emisferico."""
        tl = testo.lower()

        score_sin = sum(1 for p in self.SEGNALI_SINISTRO if p in tl) * 0.15
        score_des = sum(1 for p in self.SEGNALI_DESTRO if p in tl) * 0.15

        # Emozione alta → destro
        score_des += arousal_emotivo * 0.2

        target = score_des - score_sin
        self.bilancio = self.bilancio * 0.7 + target * 0.3
        self.bilancio = max(-1.0, min(1.0, self.bilancio))
        self.storia.append(self.bilancio)

    def istruzione(self) -> str:
        if self.bilancio < -0.3:
            return "Rispondi in modo analitico, preciso, strutturato. Meno metafore, più fatti concreti."
        elif self.bilancio > 0.3:
            return "Rispondi in modo creativo, emotivo, associativo. Usa immagini, metafore, intuizioni."
        return "Bilancia analisi e creatività."

    def emisfero_dominante(self) -> str:
        if self.bilancio < -0.3: return "sinistro (analitico)"
        elif self.bilancio > 0.3: return "destro (creativo)"
        return "equilibrio"

    def stato_per_prompt(self) -> str:
        return f"CORPO CALLOSO: {self.emisfero_dominante()}, bilancio={self.bilancio:+.2f}"


# ══════════════════════════════════════════════════════════════════
# SINAPSI CONCETTUALI — La rete associativa
# ══════════════════════════════════════════════════════════════════

class ReteSinapticaConcettuale:
    """Connessioni associative tra concetti (livello semantico).

    Complementa le sinapsi neurali di basso livello.
    Opera a livello di CONCETTI (parole, idee) piuttosto che
    di neuroni individuali.

    Apprendimento Hebbiano: concetti che co-occorrono
    si connettono più fortemente.
    """

    def __init__(self, db=None):
        self.db = db
        self.connessioni: Dict[Tuple[str, str], float] = {}

    def registra(self, concetti: List[str]):
        """Rafforza connessioni tra concetti co-occorrenti."""
        for i in range(len(concetti)):
            for j in range(i + 1, len(concetti)):
                coppia = tuple(sorted([concetti[i], concetti[j]]))
                if coppia in self.connessioni:
                    self.connessioni[coppia] = min(1.0, self.connessioni[coppia] + 0.05)
                else:
                    self.connessioni[coppia] = 0.1

        # Persisti se DB disponibile
        if self.db and concetti:
            self.db.salva_sinapsi_concettuali(concetti)

    def associazioni(self, concetto: str, n: int = 5) -> List[Tuple[str, float]]:
        """Trova i concetti più associati."""
        risultati = []
        c = concetto.lower()
        for (a, b), peso in self.connessioni.items():
            if a == c:
                risultati.append((b, peso))
            elif b == c:
                risultati.append((a, peso))

        # Cerca anche nel DB
        if self.db:
            db_assoc = self.db.cerca_sinapsi(c, n)
            for assoc, peso in db_assoc:
                if assoc not in [r[0] for r in risultati]:
                    risultati.append((assoc, peso))

        risultati.sort(key=lambda x: x[1], reverse=True)
        return risultati[:n]

    def decadimento(self):
        """Indebolisci connessioni non usate."""
        da_rimuovere = []
        for coppia in self.connessioni:
            self.connessioni[coppia] *= 0.998
            if self.connessioni[coppia] < 0.01:
                da_rimuovere.append(coppia)
        for coppia in da_rimuovere:
            del self.connessioni[coppia]

    def top_connessioni(self, n: int = 10) -> List[Tuple[str, str, float]]:
        """Le connessioni più forti."""
        ordinati = sorted(self.connessioni.items(), key=lambda x: x[1], reverse=True)
        return [(a, b, p) for (a, b), p in ordinati[:n]]

    def descrivi(self) -> str:
        top = self.top_connessioni(5)
        if not top: return "Sinapsi: nessuna connessione"
        return "Sinapsi: " + ", ".join(f"{a}<->{b}({p:.2f})" for a, b, p in top)
