"""
NUCLEO — Il livello atomico del cervello digitale.

Questo modulo implementa:
1. Neuroni individuali (modello Izhikevich)
2. Sinapsi con STDP (Spike-Timing Dependent Plasticity)
3. Dinamiche dei neurotrasmettitori
4. Popolazioni neurali

Il modello Izhikevich è stato scelto perché:
- Computazionalmente economico (2 equazioni differenziali)
- Biologicamente realistico (riproduce 20+ pattern di scarica)
- Parametrizzabile per diversi tipi di neuroni

Referenze:
- Izhikevich (2003) "Simple Model of Spiking Neurons"
- Izhikevich (2007) "Dynamical Systems in Neuroscience"
"""

import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
from datetime import datetime

from terminale_vivo.config import (
    NEURON_TYPES, SYNAPSE_CONFIG, NEUROTRANSMITTER_CONFIG,
    SIM_TIMESTEP, SPIKE_THRESHOLD
)


# ══════════════════════════════════════════════════════════════════
# NEURONI — Il mattone fondamentale
# ══════════════════════════════════════════════════════════════════

@dataclass
class Spike:
    """Un singolo spike (potenziale d'azione)."""
    neuron_id: str
    timestamp: float       # ms nella simulazione
    amplitude: float = 1.0 # normalizzato


class Neurone:
    """Neurone singolo con modello Izhikevich.

    Il modello descrive la dinamica del potenziale di membrana (v)
    e una variabile di recupero (u) che rappresenta l'inattivazione
    dei canali ionici Na+ e l'attivazione dei canali K+.

    Equazioni:
        dv/dt = 0.04v² + 5v + 140 - u + I
        du/dt = a(bv - u)

        Se v >= 30mV:
            v = c       (reset)
            u = u + d   (incremento recupero)

    Dove I è la corrente totale in ingresso (sinaptica + rumore + esterna).
    """

    def __init__(self, neuron_id: str, neuron_type: str, region: str = ""):
        if neuron_type not in NEURON_TYPES:
            raise ValueError(f"Tipo neurone sconosciuto: {neuron_type}")

        params = NEURON_TYPES[neuron_type]

        self.id = neuron_id
        self.tipo = neuron_type
        self.regione = region
        self.descrizione = params["description"]

        # Parametri Izhikevich
        self.a = params["a"]    # scala temporale recupero
        self.b = params["b"]    # sensibilità recupero
        self.c = params["c"]    # reset dopo spike
        self.d = params["d"]    # incremento recupero post-spike

        # Stato
        self.v = params["v_rest"]   # potenziale di membrana (mV)
        self.u = params["b"] * params["v_rest"]  # variabile di recupero
        self.v_rest = params["v_rest"]
        self.v_thresh = params["v_thresh"]

        # Proprietà
        self.eccitatorio = params["excitatory"]

        # Correnti
        self.I_syn = 0.0      # corrente sinaptica totale
        self.I_ext = 0.0      # corrente esterna (input)
        self.I_noise = 0.0    # rumore (stocasticità)
        self.I_mod = 0.0      # corrente modulatoria (neurotrasmettitori)

        # Spike history
        self.spikes: deque = deque(maxlen=1000)
        self.ultimo_spike: float = -1000.0  # timestamp ultimo spike
        self.in_refrattario = False
        self.refrattario_fino = 0.0

        # Statistiche
        self.spike_count = 0
        self.firing_rate = 0.0  # Hz stimato
        self.media_potenziale = self.v_rest

        # Neuromodulazione
        self.sensibilita_neuromod = {
            "dopamina": 1.0,
            "serotonina": 1.0,
            "noradrenalina": 1.0,
            "gaba": 1.0,
            "acetilcolina": 1.0,
            "glutammato": 1.0,
        }

    def ricevi_corrente(self, corrente: float, tipo: str = "sinaptica"):
        """Ricevi corrente da una sorgente."""
        if tipo == "sinaptica":
            self.I_syn += corrente
        elif tipo == "esterna":
            self.I_ext += corrente
        elif tipo == "modulatoria":
            self.I_mod += corrente
        elif tipo == "rumore":
            self.I_noise += corrente

    def step(self, t: float, dt: float = SIM_TIMESTEP) -> Optional[Spike]:
        """Avanza di un timestep. Ritorna Spike se il neurone spara.

        Implementa il modello Izhikevich con:
        - Rumore gaussiano (stocasticità biologica)
        - Periodo refrattario
        - Modulazione neurotrasmettitoriale
        """
        # Rumore intrinseco (simula stocasticità biologica)
        self.I_noise = random.gauss(0, 0.5)

        # Corrente totale
        I_total = self.I_syn + self.I_ext + self.I_noise + self.I_mod

        # Periodo refrattario assoluto (2ms)
        if self.in_refrattario and t < self.refrattario_fino:
            self.I_syn = 0.0
            self.I_ext = 0.0
            self.I_mod = 0.0
            return None
        self.in_refrattario = False

        # Integrazione Izhikevich (metodo di Eulero)
        # Doppio step per stabilità numerica
        dv = (0.04 * self.v * self.v + 5 * self.v + 140 - self.u + I_total) * dt
        du = self.a * (self.b * self.v - self.u) * dt

        self.v += dv * 0.5
        self.v += dv * 0.5
        self.u += du

        # Spike detection
        spike = None
        if self.v >= SPIKE_THRESHOLD:
            spike = Spike(neuron_id=self.id, timestamp=t)
            self.spikes.append(t)
            self.ultimo_spike = t
            self.spike_count += 1

            # Reset
            self.v = self.c
            self.u = self.u + self.d

            # Periodo refrattario
            self.in_refrattario = True
            self.refrattario_fino = t + 2.0  # 2ms refrattario assoluto

        # Clamp
        self.v = max(-100.0, min(SPIKE_THRESHOLD + 5, self.v))

        # Reset correnti (accumulate da ricevi_corrente)
        self.I_syn = 0.0
        self.I_ext = 0.0
        self.I_mod = 0.0

        # Aggiorna statistiche
        self._aggiorna_stats(t)

        return spike

    def _aggiorna_stats(self, t: float):
        """Calcola firing rate e media potenziale."""
        # Firing rate: spikes negli ultimi 1000ms
        finestra = 1000.0  # ms
        spikes_recenti = sum(1 for s in self.spikes if t - s < finestra)
        self.firing_rate = spikes_recenti * (1000.0 / finestra)  # Hz

        # Media mobile potenziale
        alpha = 0.01
        self.media_potenziale = alpha * self.v + (1 - alpha) * self.media_potenziale

    def attivazione(self) -> float:
        """Livello di attivazione normalizzato [0, 1]."""
        # Basato su firing rate normalizzato
        # Neuroni biologici: 0-200 Hz, media 1-50 Hz
        return min(1.0, self.firing_rate / 50.0)

    def reset(self):
        """Reset allo stato di riposo."""
        self.v = self.v_rest
        self.u = self.b * self.v_rest
        self.I_syn = 0.0
        self.I_ext = 0.0
        self.I_mod = 0.0
        self.I_noise = 0.0
        self.in_refrattario = False

    def __repr__(self):
        return (f"Neurone({self.id}, {self.tipo}, v={self.v:.1f}mV, "
                f"rate={self.firing_rate:.1f}Hz, spikes={self.spike_count})")


# ══════════════════════════════════════════════════════════════════
# SINAPSI — Le connessioni che apprendono
# ══════════════════════════════════════════════════════════════════

class Sinapsi:
    """Connessione sinaptica con plasticità.

    Implementa:
    - Trasmissione pesata del segnale
    - STDP (Spike-Timing Dependent Plasticity)
    - Plasticità a breve termine (facilitazione/depressione)
    - Rilascio neurotrasmettitore specifico
    - Decadimento naturale

    La regola STDP:
        Δw = A+ * exp(-Δt/τ+) se Δt > 0 (pre prima di post → LTP)
        Δw = -A- * exp(Δt/τ-)  se Δt < 0 (post prima di pre → LTD)

    Dove Δt = t_post - t_pre
    """

    def __init__(self, pre: Neurone, post: Neurone,
                 peso: float = None,
                 neurotrasmettitore: str = "glutammato",
                 tipo: str = "eccitatoria"):

        self.pre = pre
        self.post = post
        self.id = f"{pre.id}->{post.id}"

        # Peso sinaptico
        if peso is None:
            peso = random.uniform(
                SYNAPSE_CONFIG["peso_iniziale_min"],
                SYNAPSE_CONFIG["peso_iniziale_max"])
        self.peso = peso
        self.peso_iniziale = peso

        # Tipo
        self.neurotrasmettitore = neurotrasmettitore
        self.tipo = tipo  # eccitatoria, inibitoria, modulatoria

        # STDP traces
        self.trace_pre = 0.0    # traccia pre-sinaptica
        self.trace_post = 0.0   # traccia post-sinaptica

        # Plasticità a breve termine
        self.facilitazione = 1.0   # x fattore moltiplicativo
        self.depressione = 1.0     # x fattore moltiplicativo
        self.risorse = 1.0         # risorse vescicolari disponibili

        # Statistiche
        self.trasmissioni = 0
        self.ultimo_uso = 0.0
        self.ltp_totale = 0.0     # accumulo potenziamento
        self.ltd_totale = 0.0     # accumulo depressione

        # Ritardo sinaptico (0.5-2ms biologico)
        self.ritardo = random.uniform(0.5, 2.0)

        # Coda spike in transito
        self._spike_queue: deque = deque()

    def propaga(self, t: float) -> float:
        """Calcola la corrente post-sinaptica al tempo t.

        Returns:
            Corrente da iniettare nel neurone post-sinaptico.
        """
        corrente = 0.0

        # Controlla spike in coda (arrivati dopo il ritardo)
        while self._spike_queue and self._spike_queue[0] <= t:
            self._spike_queue.popleft()

            # Calcola corrente effettiva
            segno = 1.0 if self.tipo != "inibitoria" else -1.0
            efficacia = self.peso * self.facilitazione * self.depressione * self.risorse
            corrente += segno * efficacia * 10.0  # scala a mV

            # Consuma risorse vescicolari
            self.risorse *= 0.8  # deplezione
            self.trasmissioni += 1
            self.ultimo_uso = t

        return corrente

    def registra_spike_pre(self, t: float):
        """Il neurone pre-sinaptico ha sparato."""
        self._spike_queue.append(t + self.ritardo)

        # Aggiorna traccia STDP pre
        self.trace_pre = 1.0

        # STDP: pre spara, controlla traccia post (LTD se post ha sparato prima)
        if self.trace_post > 0.001:
            delta = -SYNAPSE_CONFIG["stdp_a_minus"] * self.trace_post
            self._applica_plasticita(delta)
            self.ltd_totale += abs(delta)

        # Aggiorna facilitazione
        self.facilitazione += 0.1 * (1.0 - self.facilitazione)

    def registra_spike_post(self, t: float):
        """Il neurone post-sinaptico ha sparato."""
        # Aggiorna traccia STDP post
        self.trace_post = 1.0

        # STDP: post spara, controlla traccia pre (LTP se pre ha sparato prima)
        if self.trace_pre > 0.001:
            delta = SYNAPSE_CONFIG["stdp_a_plus"] * self.trace_pre
            self._applica_plasticita(delta)
            self.ltp_totale += delta

    def _applica_plasticita(self, delta: float):
        """Modifica il peso sinaptico con limiti."""
        self.peso += delta
        self.peso = max(SYNAPSE_CONFIG["peso_minimo"],
                        min(SYNAPSE_CONFIG["peso_massimo"], self.peso))

    def tick(self, dt: float = SIM_TIMESTEP):
        """Aggiorna stato interno per un timestep."""
        # Decadimento tracce STDP
        tau_plus = SYNAPSE_CONFIG["stdp_tau_plus"]
        tau_minus = SYNAPSE_CONFIG["stdp_tau_minus"]
        self.trace_pre *= math.exp(-dt / tau_plus)
        self.trace_post *= math.exp(-dt / tau_minus)

        # Recupero risorse vescicolari
        self.risorse += (1.0 - self.risorse) * 0.01

        # Recupero facilitazione/depressione
        self.facilitazione += (1.0 - self.facilitazione) * (dt / SYNAPSE_CONFIG["facilitazione_tau"])
        self.depressione += (1.0 - self.depressione) * (dt / SYNAPSE_CONFIG["depressione_tau"])

        # Decadimento peso naturale (molto lento)
        self.peso *= SYNAPSE_CONFIG["decay_rate"]

    def forza_relativa(self) -> float:
        """Quanto è forte questa sinapsi rispetto al suo stato iniziale."""
        if self.peso_iniziale < 0.001:
            return self.peso / SYNAPSE_CONFIG["peso_iniziale_min"]
        return self.peso / self.peso_iniziale

    def __repr__(self):
        return (f"Sinapsi({self.id}, peso={self.peso:.4f}, "
                f"NT={self.neurotrasmettitore}, tx={self.trasmissioni})")


# ══════════════════════════════════════════════════════════════════
# NEUROTRASMETTITORI — La chimica del pensiero
# ══════════════════════════════════════════════════════════════════

class SistemaNeurochimico:
    """Un singolo sistema neurotrasmettitoriale.

    Modella il ciclo completo:
    1. Sintesi (produzione)
    2. Stoccaggio (vescicole)
    3. Rilascio (in risposta a spike)
    4. Legame ai recettori (effetto)
    5. Reuptake (riassorbimento)
    6. Degradazione (enzimi)

    Ogni neurotrasmettitore ha un livello che oscilla
    intorno a un baseline e influenza il comportamento globale.
    """

    def __init__(self, nome: str):
        if nome not in NEUROTRANSMITTER_CONFIG:
            raise ValueError(f"NT sconosciuto: {nome}")

        config = NEUROTRANSMITTER_CONFIG[nome]
        self.nome = nome
        self.config = config

        # Stato
        self.livello = config["baseline"]       # concentrazione nello spazio sinaptico
        self.vescicole = 1.0                     # scorte disponibili
        self.recettori_occupati = 0.0            # quanto è attivo l'effetto
        self.livello_intracellulare = 0.8        # scorte cellulari

        # Dinamiche
        self.sintesi_rate = config["sintesi_rate"]
        self.reuptake_rate = config["reuptake_rate"]
        self.degradazione_rate = config["degradazione_rate"]
        self.baseline = config["baseline"]

        # Effetti
        self.effetti = config["effetti"]

        # Storia
        self.storia: deque = deque(maxlen=500)
        self.storia.append(self.livello)

    def rilascia(self, quantita: float = 0.05):
        """Rilascio nel gap sinaptico (triggered da spike)."""
        rilascio_effettivo = min(quantita * self.vescicole, self.livello_intracellulare * 0.1)
        self.livello += rilascio_effettivo
        self.vescicole -= rilascio_effettivo * 0.5
        self.livello_intracellulare -= rilascio_effettivo
        self.livello = min(self.config["max_livello"], self.livello)

    def stimola(self, delta: float):
        """Stimolazione diretta (da input esterno)."""
        self.livello += delta
        self.livello = max(self.config["min_livello"],
                           min(self.config["max_livello"], self.livello))

    def tick(self, dt: float = 1.0):
        """Aggiorna per un tick temporale.

        Simula:
        - Sintesi: produzione continua
        - Reuptake: riassorbimento dal gap sinaptico
        - Degradazione: enzimi che distruggono NT
        - Omeostasi: tendenza verso baseline
        """
        # Sintesi (riempie vescicole e scorte intracellulari)
        self.livello_intracellulare += self.sintesi_rate * dt
        self.livello_intracellulare = min(1.0, self.livello_intracellulare)
        self.vescicole += self.sintesi_rate * 0.5 * dt
        self.vescicole = min(1.0, self.vescicole)

        # Reuptake (rimuove dal gap, riporta intracellulare)
        reuptake = self.livello * self.reuptake_rate * dt
        self.livello -= reuptake
        self.livello_intracellulare += reuptake * 0.8  # non tutto viene riciclato

        # Degradazione enzimatica
        self.livello -= self.livello * self.degradazione_rate * dt

        # Omeostasi (tendenza lenta verso baseline)
        diff = self.baseline - self.livello
        self.livello += diff * 0.005 * dt

        # Clamp
        self.livello = max(self.config["min_livello"],
                           min(self.config["max_livello"], self.livello))

        # Recettori occupati (proporzionale al livello)
        self.recettori_occupati = self.livello / self.config["max_livello"]

        # Storia
        self.storia.append(self.livello)

    def effetto(self, nome_effetto: str) -> float:
        """Calcola l'effetto specifico basato sul livello attuale."""
        if nome_effetto not in self.effetti:
            return 0.0
        # L'effetto è proporzionale alla deviazione dal baseline
        dev = self.livello - self.baseline
        return dev * self.effetti[nome_effetto]

    def is_alto(self) -> bool:
        return self.livello > self.baseline + 0.15

    def is_basso(self) -> bool:
        return self.livello < self.baseline - 0.15

    def trend(self) -> str:
        """Trend recente."""
        if len(self.storia) < 10:
            return "stabile"
        recente = list(self.storia)[-10:]
        diff = recente[-1] - recente[0]
        if diff > 0.05: return "in_salita"
        elif diff < -0.05: return "in_discesa"
        return "stabile"

    def descrivi(self) -> str:
        livello_str = "ALTO" if self.is_alto() else "BASSO" if self.is_basso() else "medio"
        return f"{self.nome}: {self.livello:.3f} ({livello_str}, {self.trend()})"

    def __repr__(self):
        return f"NT({self.nome}={self.livello:.3f})"


class Neurochimica:
    """Sistema neurochimico completo — tutti i neurotrasmettitori."""

    def __init__(self):
        self.sistemi: Dict[str, SistemaNeurochimico] = {}
        for nome in NEUROTRANSMITTER_CONFIG:
            self.sistemi[nome] = SistemaNeurochimico(nome)

    def __getitem__(self, nome: str) -> SistemaNeurochimico:
        return self.sistemi[nome]

    def tick(self, dt: float = 1.0):
        """Aggiorna tutti i sistemi."""
        for sistema in self.sistemi.values():
            sistema.tick(dt)

    def livelli(self) -> Dict[str, float]:
        """Tutti i livelli attuali."""
        return {nome: s.livello for nome, s in self.sistemi.items()}

    def temperatura_modulata(self, base: float) -> float:
        """Calcola la temperatura del modello modulata dalla neurochimica."""
        temp = base
        for sistema in self.sistemi.values():
            if "temperatura" in sistema.effetti:
                temp += sistema.effetto("temperatura")
        return max(0.3, min(1.0, temp))

    def analizza_input(self, testo: str):
        """Analizza un input testuale e modula i neurotrasmettitori.

        Mappa segnali linguistici → risposte neurochimiche.
        Non è una simulazione perfetta, ma cattura i pattern:
        - Novità, ricompensa → dopamina
        - Stabilità, gentilezza → serotonina
        - Urgenza, sorpresa → noradrenalina
        - Calma, stop → GABA
        - Domande, apprendimento → acetilcolina
        - Eccitazione generale → glutammato
        """
        tl = testo.lower()
        parole = tl.split()
        lunghezza = len(parole)

        # ── Dopamina (ricompensa, novità) ───────────────────
        segnali_da = ["wow", "incredibile", "fantastico", "bravo", "forte",
                      "pazzesco", "geniale", "bellissimo", "perfetto", "assurdo",
                      "interessante", "nuovo", "scoperta", "idea", "eureka"]
        hits_da = sum(1 for p in segnali_da if p in tl)
        if hits_da > 0:
            self.sistemi["dopamina"].stimola(0.04 * hits_da)
        if "?" in testo:  # Le domande stimolano curiosità
            self.sistemi["dopamina"].stimola(0.02)

        # ── Serotonina (stabilità, positività) ──────────────
        segnali_5ht = ["grazie", "bravo", "bene", "ok", "perfetto", "tranquillo",
                       "calmo", "piacere", "amici", "soci", "bello", "gentile"]
        hits_5ht = sum(1 for p in segnali_5ht if p in tl)
        if hits_5ht > 0:
            self.sistemi["serotonina"].stimola(0.04 * hits_5ht)

        # Negatività deprime serotonina
        segnali_neg = ["triste", "male", "brutto", "terribile", "orribile", "schifo"]
        hits_neg = sum(1 for p in segnali_neg if p in tl)
        if hits_neg > 0:
            self.sistemi["serotonina"].stimola(-0.03 * hits_neg)

        # ── Noradrenalina (allerta, novità) ─────────────────
        if lunghezza > 30:
            self.sistemi["noradrenalina"].stimola(0.05)
        if "!" in testo:
            self.sistemi["noradrenalina"].stimola(0.03 * testo.count("!"))
        segnali_ne = ["urgente", "subito", "ora", "attenzione", "importante",
                      "pericolo", "paura", "shock", "aspetta"]
        hits_ne = sum(1 for p in segnali_ne if p in tl)
        if hits_ne > 0:
            self.sistemi["noradrenalina"].stimola(0.05 * hits_ne)

        # Input completamente nuovo (poche parole comuni) → sorpresa
        if lunghezza > 5:
            parole_comuni = {"il", "la", "di", "a", "e", "che", "non", "è", "un"}
            rare = sum(1 for p in parole if p not in parole_comuni and len(p) > 4)
            if rare / lunghezza > 0.5:
                self.sistemi["noradrenalina"].stimola(0.04)

        # ── GABA (inibizione, calma) ────────────────────────
        segnali_gaba = ["basta", "fermati", "stop", "calma", "cambia",
                        "altro", "diverso", "no", "piedi per terra",
                        "concreto", "pratico", "non cascarci"]
        hits_gaba = sum(1 for p in segnali_gaba if p in tl)
        if hits_gaba > 0:
            self.sistemi["gaba"].stimola(0.06 * hits_gaba)

        # ── Acetilcolina (apprendimento, attenzione) ────────
        segnali_ach = ["come funziona", "spiega", "perché", "cosa significa",
                       "insegnami", "capire", "studiare", "analizza",
                       "tecnic", "scient", "quantistic", "neuron", "cervello"]
        hits_ach = sum(1 for p in segnali_ach if p in tl)
        if hits_ach > 0:
            self.sistemi["acetilcolina"].stimola(0.05 * hits_ach)

        # ── Glutammato (eccitazione generale) ───────────────
        if lunghezza > 10:
            self.sistemi["glutammato"].stimola(0.02)
        if hits_da + hits_ne > 2:
            self.sistemi["glutammato"].stimola(0.04)

    def descrivi_tutti(self) -> str:
        """Descrizione testuale completa."""
        return " | ".join(s.descrivi() for s in self.sistemi.values())

    def stato_per_prompt(self) -> str:
        """Stato formattato per il system prompt del modello."""
        parti = []
        for nome, sistema in self.sistemi.items():
            livello = sistema.livello
            trend = sistema.trend()
            if livello > sistema.baseline + 0.15:
                parti.append(f"{nome}: ALTO ({livello:.2f}, {trend})")
            elif livello < sistema.baseline - 0.15:
                parti.append(f"{nome}: BASSO ({livello:.2f}, {trend})")
            else:
                parti.append(f"{nome}: {livello:.2f} ({trend})")
        return "\n".join(parti)

    def salva_stato(self) -> Dict:
        """Serializza stato per persistenza."""
        return {
            nome: {
                "livello": s.livello,
                "vescicole": s.vescicole,
                "intracellulare": s.livello_intracellulare,
            }
            for nome, s in self.sistemi.items()
        }

    def carica_stato(self, stato: Dict):
        """Ripristina stato da persistenza."""
        for nome, dati in stato.items():
            if nome in self.sistemi:
                self.sistemi[nome].livello = dati.get("livello", self.sistemi[nome].baseline)
                self.sistemi[nome].vescicole = dati.get("vescicole", 1.0)
                self.sistemi[nome].livello_intracellulare = dati.get("intracellulare", 0.8)


# ══════════════════════════════════════════════════════════════════
# POPOLAZIONE NEURALE — Gruppi funzionali
# ══════════════════════════════════════════════════════════════════

class PopolazioneNeurale:
    """Un gruppo di neuroni che funziona come unità.

    Rappresenta un circuito locale (es: una colonna corticale,
    un nucleo sottocorticale, un modulo funzionale).

    La popolazione calcola statistiche aggregate che vengono
    usate per modulare il comportamento del sistema.
    """

    def __init__(self, nome: str, regione: str):
        self.nome = nome
        self.regione = regione
        self.neuroni: Dict[str, Neurone] = {}
        self.sinapsi_interne: List[Sinapsi] = []
        self.sinapsi_afferenti: List[Sinapsi] = []  # in arrivo
        self.sinapsi_efferenti: List[Sinapsi] = []   # in uscita

    def aggiungi_neurone(self, neurone: Neurone):
        """Aggiungi un neurone alla popolazione."""
        self.neuroni[neurone.id] = neurone

    def crea_connessioni_interne(self, probabilita: float = 0.3, peso_base: float = None):
        """Crea connessioni casuali tra neuroni della popolazione.

        Segue il principio di connettività corticale:
        ~30% di probabilità di connessione tra neuroni vicini.
        """
        neuron_list = list(self.neuroni.values())
        for i, pre in enumerate(neuron_list):
            for j, post in enumerate(neuron_list):
                if i == j:
                    continue
                if random.random() < probabilita:
                    # Tipo sinapsi dipende dal neurone pre
                    if pre.eccitatorio:
                        tipo = "eccitatoria"
                        nt = "glutammato"
                    else:
                        tipo = "inibitoria"
                        nt = "gaba"

                    peso = peso_base if peso_base else random.uniform(
                        SYNAPSE_CONFIG["peso_iniziale_min"],
                        SYNAPSE_CONFIG["peso_iniziale_max"])

                    syn = Sinapsi(pre, post, peso=peso,
                                  neurotrasmettitore=nt, tipo=tipo)
                    self.sinapsi_interne.append(syn)

    def inietta_corrente(self, corrente: float, neuron_type: str = None):
        """Inietta corrente in tutti i neuroni (o solo di un tipo)."""
        for neurone in self.neuroni.values():
            if neuron_type is None or neurone.tipo == neuron_type:
                neurone.ricevi_corrente(corrente, "esterna")

    def step(self, t: float, dt: float = SIM_TIMESTEP) -> List[Spike]:
        """Simula un timestep per tutta la popolazione.

        1. Propaga sinapsi interne
        2. Step di ogni neurone
        3. Registra spike per STDP
        """
        spikes = []

        # 1. Propaga correnti sinaptiche
        for syn in self.sinapsi_interne:
            corrente = syn.propaga(t)
            if corrente != 0:
                syn.post.ricevi_corrente(corrente, "sinaptica")
            syn.tick(dt)

        # 2. Step neuroni
        for neurone in self.neuroni.values():
            spike = neurone.step(t, dt)
            if spike:
                spikes.append(spike)

                # 3. Notifica sinapsi (per STDP)
                for syn in self.sinapsi_interne:
                    if syn.pre.id == neurone.id:
                        syn.registra_spike_pre(t)
                    elif syn.post.id == neurone.id:
                        syn.registra_spike_post(t)

                # Notifica sinapsi efferenti
                for syn in self.sinapsi_efferenti:
                    if syn.pre.id == neurone.id:
                        syn.registra_spike_pre(t)

        return spikes

    # ── Statistiche ─────────────────────────────────────────

    def attivazione_media(self) -> float:
        """Attivazione media della popolazione [0, 1]."""
        if not self.neuroni:
            return 0.0
        return sum(n.attivazione() for n in self.neuroni.values()) / len(self.neuroni)

    def firing_rate_medio(self) -> float:
        """Firing rate medio (Hz)."""
        if not self.neuroni:
            return 0.0
        return sum(n.firing_rate for n in self.neuroni.values()) / len(self.neuroni)

    def neuroni_attivi(self) -> int:
        """Quanti neuroni stanno sparando."""
        return sum(1 for n in self.neuroni.values() if n.firing_rate > 1.0)

    def rapporto_eccitazione_inibizione(self) -> float:
        """Bilancio E/I. Valore sano: ~0.8."""
        exc = [n for n in self.neuroni.values() if n.eccitatorio]
        inh = [n for n in self.neuroni.values() if not n.eccitatorio]
        if not inh:
            return float('inf')
        rate_exc = sum(n.firing_rate for n in exc) / max(len(exc), 1)
        rate_inh = sum(n.firing_rate for n in inh) / max(len(inh), 1)
        if rate_inh < 0.01:
            return 10.0
        return rate_exc / rate_inh

    def spike_count_totale(self) -> int:
        return sum(n.spike_count for n in self.neuroni.values())

    def sinapsi_piu_forti(self, n: int = 5) -> List[Sinapsi]:
        """Le N sinapsi interne più forti."""
        return sorted(self.sinapsi_interne, key=lambda s: s.peso, reverse=True)[:n]

    def descrivi(self) -> str:
        return (f"{self.nome} ({self.regione}): "
                f"{len(self.neuroni)} neuroni, "
                f"attivazione={self.attivazione_media():.3f}, "
                f"rate={self.firing_rate_medio():.1f}Hz, "
                f"attivi={self.neuroni_attivi()}/{len(self.neuroni)}")

    def __repr__(self):
        return f"Pop({self.nome}, n={len(self.neuroni)}, act={self.attivazione_media():.2f})"


# ══════════════════════════════════════════════════════════════════
# ANALIZZATORE INPUT → CORRENTI NEURALI
# ══════════════════════════════════════════════════════════════════

class AnalizzatoreInput:
    """Converte input testuale in pattern di corrente neurale.

    È il "sistema sensoriale" del cervello digitale:
    trasforma il linguaggio in segnali elettrici che
    vengono iniettati nelle diverse regioni cerebrali.

    Non è una simulazione perfetta del sistema uditivo —
    è una mappa funzionale che preserva le relazioni:
    - Contenuto emotivo → amigdala
    - Novità → locus coeruleus
    - Domande → corteccia prefrontale
    - Riferimenti a memoria → ippocampo
    - Ricompensa → nuclei basali
    """

    # Pattern di riconoscimento
    PATTERNS = {
        "emotivo_positivo": [
            "bello", "fantastico", "bravo", "forte", "wow", "incredibile",
            "grazie", "amore", "felice", "contento", "perfetto"
        ],
        "emotivo_negativo": [
            "triste", "paura", "brutto", "male", "terribile", "orribile",
            "rabbia", "frustrato", "delusione", "ansioso"
        ],
        "cognitivo": [
            "come", "perché", "cosa", "quando", "dove", "chi",
            "spiega", "analizza", "ragiona", "pensa", "capire"
        ],
        "novita": [
            "nuovo", "diverso", "strano", "mai", "prima volta",
            "scoperta", "cambiamento", "sorpresa", "inaspettato"
        ],
        "memoria": [
            "ricordi", "ieri", "prima", "avevi detto", "ci siamo",
            "volta scorsa", "passato", "quella volta"
        ],
        "ricompensa": [
            "bravo", "giusto", "esatto", "perfetto", "sì", "ok",
            "bene", "ottimo", "funziona"
        ],
        "inibizione": [
            "no", "stop", "basta", "fermati", "sbagliato", "non",
            "calma", "aspetta", "piano"
        ],
        "sociale": [
            "amici", "soci", "insieme", "noi", "team", "progetto",
            "collabor", "condivid"
        ],
        "meta_cognitivo": [
            "coscienza", "pensiero", "mente", "cervello", "neuron",
            "intelligenza", "consapevol", "simulazione", "realtà"
        ],
        "tecnico": [
            "codice", "python", "funzione", "variabile", "algoritmo",
            "database", "api", "server", "computer"
        ],
    }

    @classmethod
    def analizza(cls, testo: str) -> Dict[str, float]:
        """Analizza il testo e ritorna correnti per ogni regione.

        Returns:
            Dict regione → intensità corrente [0, 1]
        """
        tl = testo.lower()
        scores = defaultdict(float)

        # Calcola score per ogni pattern
        for categoria, parole in cls.PATTERNS.items():
            hits = sum(1 for p in parole if p in tl)
            if hits > 0:
                scores[categoria] = min(1.0, hits * 0.2)

        # Mappa pattern → regioni con correnti
        correnti = {
            "corteccia_prefrontale": 0.0,
            "amigdala": 0.0,
            "ippocampo": 0.0,
            "nuclei_basali": 0.0,
            "nuclei_rafe": 0.0,
            "locus_coeruleus": 0.0,
            "nucleo_basale_meynert": 0.0,
            "talamo": 0.0,
            "corteccia_cingolata": 0.0,
            "default_mode_network": 0.0,
        }

        # Ogni input passa dal talamo (relay sensoriale)
        correnti["talamo"] = min(1.0, len(testo.split()) * 0.05)

        # Contenuto emotivo → amigdala
        correnti["amigdala"] = max(
            scores.get("emotivo_positivo", 0),
            scores.get("emotivo_negativo", 0)
        )

        # Contenuto cognitivo → prefrontale
        correnti["corteccia_prefrontale"] = max(
            scores.get("cognitivo", 0),
            scores.get("tecnico", 0),
            scores.get("meta_cognitivo", 0)
        )

        # Novità → locus coeruleus (noradrenalina)
        correnti["locus_coeruleus"] = scores.get("novita", 0)
        if "!" in testo:
            correnti["locus_coeruleus"] += 0.2
        if len(testo.split()) > 30:
            correnti["locus_coeruleus"] += 0.15

        # Memoria → ippocampo
        correnti["ippocampo"] = scores.get("memoria", 0)

        # Ricompensa → nuclei basali (dopamina)
        correnti["nuclei_basali"] = scores.get("ricompensa", 0)

        # Inibizione → aumento GABA via rafe
        correnti["nuclei_rafe"] = scores.get("inibizione", 0) * 0.5

        # Apprendimento → nucleo basale (acetilcolina)
        correnti["nucleo_basale_meynert"] = max(
            scores.get("cognitivo", 0),
            scores.get("tecnico", 0)
        ) * 0.7

        # Conflitto → cingolata
        if scores.get("emotivo_positivo", 0) > 0 and scores.get("emotivo_negativo", 0) > 0:
            correnti["corteccia_cingolata"] = 0.6
        if scores.get("inibizione", 0) > 0 and scores.get("ricompensa", 0) > 0:
            correnti["corteccia_cingolata"] += 0.3

        # Sociale → serotonina
        if scores.get("sociale", 0) > 0:
            correnti["nuclei_rafe"] += scores["sociale"] * 0.4

        # DMN: basso in presenza di input forte, alto in assenza
        input_totale = sum(correnti.values())
        correnti["default_mode_network"] = max(0, 0.5 - input_totale * 0.1)

        # Normalizza
        for k in correnti:
            correnti[k] = max(0.0, min(1.0, correnti[k]))

        return correnti

    @classmethod
    def estrai_concetti(cls, testo: str) -> List[str]:
        """Estrai concetti chiave per le sinapsi associative."""
        parole_stop = {
            "il", "lo", "la", "le", "i", "gli", "un", "una", "di",
            "a", "da", "in", "con", "su", "per", "tra", "fra", "e",
            "o", "ma", "che", "non", "è", "sono", "ha", "ho", "come",
            "cosa", "se", "questo", "quello", "anche", "poi", "già",
            "the", "is", "a", "an", "and", "or", "but", "to", "of",
            "in", "on", "for", "with", "that", "this", "it", "be",
            "mi", "ti", "ci", "vi", "si", "me", "te", "lui", "lei",
            "noi", "voi", "loro", "mio", "tuo", "suo", "nostro",
        }
        parole = testo.lower().split()
        concetti = []
        for p in parole:
            pulita = p.strip(".,!?;:\"'()[]{}«»—–")
            if len(pulita) > 3 and pulita not in parole_stop:
                concetti.append(pulita)
        return list(set(concetti))[:15]
