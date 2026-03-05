"""
CONFIGURAZIONE — Il Terminale Vivo v0.7
Tutti i parametri del cervello digitale.

Ogni costante ha un significato biologico:
i numeri non sono arbitrari, sono derivati da
valori reali ridimensionati per la simulazione.
"""

from pathlib import Path

# ── Percorsi ────────────────────────────────────────────────────
BASE_DIR = Path.home() / ".terminale_vivo"
DB_PATH = BASE_DIR / "memoria.db"
PID_FILE = BASE_DIR / "daemon.pid"
BRAIN_STATE_FILE = BASE_DIR / "brain_state.json"

# ── API & Modello ───────────────────────────────────────────────
MODEL = "mistral-small-latest"
MAX_TOKENS = 250
BASE_TEMPERATURE = 0.85
THINKING_BUDGET = 300

# ── Terminale ───────────────────────────────────────────────────
PAUSA_PENSIERO_MIN = 2.0          # secondi tra frammenti
PAUSA_PENSIERO_MAX = 5.0
MAX_FRAMMENTI = 4                  # max frammenti consecutivi
MAX_STORIA = 40                    # messaggi in contesto
MAX_FILE_CHARS = 15000
AGGIORNA_PROFILO_OGNI = 10

# ── Pensieri spontanei (DMN) ────────────────────────────────────
PENSIERO_SPONTANEO_MIN = 120       # secondi
PENSIERO_SPONTANEO_MAX = 360

# ── Demone ──────────────────────────────────────────────────────
DAEMON_PENSIERO_MIN = 900          # secondi (15 min)
DAEMON_PENSIERO_MAX = 3600         # secondi (60 min)
DAEMON_NOTIFICA = True
DAEMON_MAX_TOKENS = 200

# ══════════════════════════════════════════════════════════════════
# PARAMETRI NEURALI — IL CUORE DEL CERVELLO
# ══════════════════════════════════════════════════════════════════

# ── Modello Izhikevich ──────────────────────────────────────────
# v' = 0.04v² + 5v + 140 - u + I
# u' = a(bv - u)
# se v >= 30mV: v = c, u = u + d
#
# a: scala temporale del recupero (più piccolo = più lento)
# b: sensibilità del recupero al sottosoglia
# c: valore reset dopo spike
# d: incremento recupero dopo spike

NEURON_TYPES = {
    # Corticali eccitatori (piramidali)
    "pyramidal_RS": {           # Regular Spiking — il neurone standard
        "a": 0.02, "b": 0.2, "c": -65.0, "d": 8.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": True,
        "description": "Neurone piramidale a scarica regolare. Costituisce ~80% della corteccia."
    },
    "pyramidal_IB": {           # Intrinsically Bursting — scariche a raffica
        "a": 0.02, "b": 0.2, "c": -55.0, "d": 4.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": True,
        "description": "Piramidale a raffica. Layer 5 corteccia. Proiezioni lunghe."
    },
    "pyramidal_CH": {           # Chattering — scariche ritmiche veloci
        "a": 0.02, "b": 0.2, "c": -50.0, "d": 2.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": True,
        "description": "Piramidale chattering. Genera oscillazioni gamma (30-80 Hz)."
    },

    # Interneuroni inibitori (GABAergici)
    "interneuron_FS": {         # Fast Spiking — il freno del cervello
        "a": 0.1, "b": 0.2, "c": -65.0, "d": 2.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": False,
        "description": "Interneurone fast-spiking. Inibizione rapida. Parvalbumina+."
    },
    "interneuron_LTS": {        # Low-Threshold Spiking — inibizione tonica
        "a": 0.02, "b": 0.25, "c": -65.0, "d": 2.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": False,
        "description": "Interneurone LTS. Inibizione lenta e tonica. Somatostatina+."
    },

    # Neuroni modulatori (neurotrasmettitori specifici)
    "dopaminergic": {           # VTA/Substantia nigra
        "a": 0.02, "b": 0.2, "c": -65.0, "d": 6.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": True,     # Modulatorio, non strettamente eccitatorio
        "description": "Neurone dopaminergico. Ricompensa, motivazione, apprendimento."
    },
    "serotonergic": {           # Nuclei del rafe
        "a": 0.02, "b": 0.2, "c": -65.0, "d": 6.0,
        "v_rest": -65.0, "v_thresh": -55.0,
        "excitatory": True,
        "description": "Neurone serotoninergico. Umore, stabilità, inibizione impulsi."
    },
    "noradrenergic": {          # Locus coeruleus
        "a": 0.02, "b": 0.2, "c": -65.0, "d": 6.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": True,
        "description": "Neurone noradrenergico. Allerta, attenzione, fight-or-flight."
    },
    "cholinergic": {            # Nucleo basale
        "a": 0.02, "b": 0.2, "c": -65.0, "d": 6.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": True,
        "description": "Neurone colinergico. Attenzione, apprendimento, memoria."
    },

    # Neuroni ippocampali
    "hippocampal_place": {      # Cellule di posizione
        "a": 0.02, "b": 0.2, "c": -65.0, "d": 8.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": True,
        "description": "Cellula di posizione ippocampale. Encoding spaziale e contestuale."
    },
    "hippocampal_grid": {       # Cellule griglia (corteccia entorinale)
        "a": 0.02, "b": 0.2, "c": -65.0, "d": 8.0,
        "v_rest": -70.0, "v_thresh": -55.0,
        "excitatory": True,
        "description": "Cellula griglia. Navigazione nello spazio concettuale."
    },
}

# ── Sinapsi ─────────────────────────────────────────────────────

SYNAPSE_CONFIG = {
    "peso_iniziale_min": 0.05,
    "peso_iniziale_max": 0.3,
    "peso_massimo": 1.0,
    "peso_minimo": 0.001,

    # STDP: Spike-Timing Dependent Plasticity
    # Se pre spara PRIMA di post → rafforza (LTP)
    # Se pre spara DOPO post → indebolisce (LTD)
    "stdp_a_plus": 0.01,         # ampiezza LTP
    "stdp_a_minus": 0.012,       # ampiezza LTD (leggermente maggiore → stabilità)
    "stdp_tau_plus": 20.0,       # costante tempo LTP (ms)
    "stdp_tau_minus": 20.0,      # costante tempo LTD (ms)

    # Plasticità a breve termine
    "facilitazione_tau": 200.0,   # ms
    "depressione_tau": 500.0,     # ms

    # Decadimento
    "decay_rate": 0.999,          # per tick di simulazione
    "pruning_threshold": 0.005,   # sotto questo → eliminata
}

# ── Neurotrasmettitori ──────────────────────────────────────────

NEUROTRANSMITTER_CONFIG = {
    "dopamina": {
        "baseline": 0.5,
        "sintesi_rate": 0.01,       # quanto veloce si produce
        "reuptake_rate": 0.05,      # quanto veloce viene riassorbito
        "degradazione_rate": 0.02,  # quanto veloce si degrada
        "max_livello": 1.0,
        "min_livello": 0.05,
        "effetti": {
            "temperatura": +0.12,    # modulazione temperatura modello
            "curiosita": +0.15,
            "motivazione": +0.2,
            "creativita": +0.1,
        },
        "descrizione": "Ricompensa, motivazione, apprendimento per rinforzo, piacere anticipatorio"
    },
    "serotonina": {
        "baseline": 0.5,
        "sintesi_rate": 0.008,
        "reuptake_rate": 0.04,
        "degradazione_rate": 0.015,
        "max_livello": 1.0,
        "min_livello": 0.05,
        "effetti": {
            "temperatura": -0.05,
            "stabilita": +0.2,
            "pazienza": +0.15,
            "inibizione_impulsi": +0.1,
        },
        "descrizione": "Stabilità emotiva, umore, inibizione, sazietà, ciclo sonno-veglia"
    },
    "noradrenalina": {
        "baseline": 0.3,
        "sintesi_rate": 0.015,
        "reuptake_rate": 0.06,
        "degradazione_rate": 0.03,
        "max_livello": 1.0,
        "min_livello": 0.02,
        "effetti": {
            "temperatura": +0.06,
            "allerta": +0.25,
            "attenzione": +0.15,
            "variabilita": +0.1,
        },
        "descrizione": "Allerta, attenzione, risposta allo stress, fight-or-flight"
    },
    "gaba": {
        "baseline": 0.5,
        "sintesi_rate": 0.012,
        "reuptake_rate": 0.05,
        "degradazione_rate": 0.02,
        "max_livello": 1.0,
        "min_livello": 0.1,
        "effetti": {
            "temperatura": -0.1,
            "inibizione": +0.3,
            "calma": +0.2,
            "anti_loop": +0.25,
        },
        "descrizione": "Principale inibitore. Calma, anti-ansia, previene eccitazione eccessiva"
    },
    "acetilcolina": {
        "baseline": 0.5,
        "sintesi_rate": 0.01,
        "reuptake_rate": 0.07,
        "degradazione_rate": 0.025,
        "max_livello": 1.0,
        "min_livello": 0.05,
        "effetti": {
            "temperatura": +0.03,
            "apprendimento": +0.2,
            "attenzione_focus": +0.2,
            "memoria_encoding": +0.15,
        },
        "descrizione": "Attenzione, apprendimento, memoria, contrazioni muscolari"
    },
    "glutammato": {
        "baseline": 0.6,
        "sintesi_rate": 0.015,
        "reuptake_rate": 0.08,
        "degradazione_rate": 0.03,
        "max_livello": 1.0,
        "min_livello": 0.1,
        "effetti": {
            "eccitazione": +0.3,
            "plasticita": +0.2,
            "ltp": +0.15,
        },
        "descrizione": "Principale eccitatorio. Essenziale per plasticità e LTP"
    },
}

# ── Regioni Cerebrali ───────────────────────────────────────────
# Ogni regione ha un numero di neuroni simulati e connessioni specifiche

REGION_CONFIG = {
    "corteccia_prefrontale": {
        "neuroni": {
            "pyramidal_RS": 300,     # Neuroni decisionali
            "pyramidal_IB": 10,     # Proiezioni lunghe
            "interneuron_FS": 15,   # Inibizione rapida
            "interneuron_LTS": 5,   # Inibizione tonica
        },
        "funzioni": ["pianificazione", "decisioni", "inibizione", "working_memory"],
        "descrizione": "Lobi frontali. Funzioni esecutive, filtro tra pensiero e azione."
    },
    "amigdala": {
        "neuroni": {
            "pyramidal_RS": 20,     # Valutazione emotiva
            "interneuron_FS": 10,   # Modulazione paura
            "interneuron_LTS": 5,
        },
        "funzioni": ["emozioni", "paura", "ricompensa", "memoria_emotiva"],
        "descrizione": "Centro emotivo. Etichetta ogni esperienza con valenza emotiva."
    },
    "ippocampo": {
        "neuroni": {
            "hippocampal_place": 25, # Encoding esperienze
            "hippocampal_grid": 10,  # Navigazione concettuale
            "pyramidal_RS": 15,      # CA1/CA3
            "interneuron_FS": 10,    # Gating
        },
        "funzioni": ["memoria_encoding", "consolidamento", "pattern_completion", "navigazione"],
        "descrizione": "Formazione memorie. Trasforma esperienze in ricordi permanenti."
    },
    "nuclei_basali": {
        "neuroni": {
            "dopaminergic": 20,     # VTA
            "pyramidal_RS": 10,     # Striato
            "interneuron_FS": 10,   # GPi/GPe
        },
        "funzioni": ["ricompensa", "abitudini", "selezione_azione", "motivazione"],
        "descrizione": "Sistema ricompensa. Dopamina, motivazione, apprendimento per rinforzo."
    },
    "nuclei_rafe": {
        "neuroni": {
            "serotonergic": 15,     # Proiezioni diffuse
        },
        "funzioni": ["umore", "stabilita", "impulsi", "sonno"],
        "descrizione": "Sorgente serotonina. Regola umore e stabilità globale."
    },
    "locus_coeruleus": {
        "neuroni": {
            "noradrenergic": 15,    # Proiezioni diffuse
        },
        "funzioni": ["allerta", "attenzione", "stress", "novita"],
        "descrizione": "Sorgente noradrenalina. Sistema d'allarme cerebrale."
    },
    "nucleo_basale_meynert": {
        "neuroni": {
            "cholinergic": 15,      # Proiezioni a corteccia
        },
        "funzioni": ["attenzione", "apprendimento", "memoria"],
        "descrizione": "Sorgente acetilcolina. Modula attenzione e apprendimento corticale."
    },
    "talamo": {
        "neuroni": {
            "pyramidal_RS": 20,     # Relay
            "interneuron_FS": 10,   # Gating
        },
        "funzioni": ["relay", "filtro_sensoriale", "gating", "sincronizzazione"],
        "descrizione": "Relay centrale. Filtra e indirizza informazioni a tutta la corteccia."
    },
    "corteccia_cingolata": {
        "neuroni": {
            "pyramidal_RS": 15,
            "interneuron_FS": 5,
        },
        "funzioni": ["conflitto", "errori", "monitoraggio", "dolore_sociale"],
        "descrizione": "Rileva conflitti e errori. Interfaccia tra emozione e cognizione."
    },
    "default_mode_network": {
        "neuroni": {
            "pyramidal_RS": 20,     # mPFC
            "pyramidal_CH": 10,     # Oscillazioni
            "interneuron_LTS": 5,   # Inibizione lenta
        },
        "funzioni": ["pensiero_spontaneo", "introspezione", "simulazione", "mind_wandering"],
        "descrizione": "Rete del default. Attiva a riposo. Pensieri spontanei, sé, simulazione."
    },
}

# ── Connessioni Inter-Regionali ─────────────────────────────────
# Rappresentano i fasci di fibre nervose (materia bianca)

CONNECTIONS = [
    # (sorgente, destinazione, forza, tipo)
    # Corpo calloso (emisferi)
    ("corteccia_prefrontale", "default_mode_network", 0.4, "bidirezionale"),
    ("corteccia_prefrontale", "amigdala", 0.5, "inibitoria"),         # PFC inibisce amigdala
    ("corteccia_prefrontale", "nuclei_basali", 0.4, "eccitatoria"),
    ("corteccia_prefrontale", "talamo", 0.3, "eccitatoria"),

    # Sistema limbico
    ("amigdala", "ippocampo", 0.6, "eccitatoria"),        # Emozioni potenziano memoria
    ("amigdala", "corteccia_prefrontale", 0.3, "eccitatoria"),  # Bottom-up
    ("amigdala", "nuclei_basali", 0.4, "eccitatoria"),
    ("amigdala", "locus_coeruleus", 0.5, "eccitatoria"),  # Paura → allerta

    # Memoria
    ("ippocampo", "corteccia_prefrontale", 0.4, "eccitatoria"),
    ("ippocampo", "amigdala", 0.3, "eccitatoria"),
    ("ippocampo", "default_mode_network", 0.5, "eccitatoria"),  # Ricordi in DMN

    # Neuromodulatori (proiezioni diffuse)
    ("nuclei_basali", "corteccia_prefrontale", 0.5, "modulatoria"),   # DA → PFC
    ("nuclei_basali", "amigdala", 0.3, "modulatoria"),
    ("nuclei_basali", "ippocampo", 0.4, "modulatoria"),
    ("nuclei_rafe", "corteccia_prefrontale", 0.4, "modulatoria"),     # 5-HT diffusa
    ("nuclei_rafe", "amigdala", 0.5, "modulatoria"),                  # 5-HT calma amigdala
    ("nuclei_rafe", "default_mode_network", 0.3, "modulatoria"),
    ("locus_coeruleus", "corteccia_prefrontale", 0.5, "modulatoria"), # NE → PFC
    ("locus_coeruleus", "amigdala", 0.4, "modulatoria"),
    ("locus_coeruleus", "ippocampo", 0.4, "modulatoria"),
    ("locus_coeruleus", "talamo", 0.5, "modulatoria"),
    ("nucleo_basale_meynert", "corteccia_prefrontale", 0.5, "modulatoria"),  # ACh
    ("nucleo_basale_meynert", "ippocampo", 0.6, "modulatoria"),

    # Talamo (relay)
    ("talamo", "corteccia_prefrontale", 0.5, "eccitatoria"),
    ("talamo", "amigdala", 0.3, "eccitatoria"),
    ("talamo", "corteccia_cingolata", 0.4, "eccitatoria"),

    # Cingolata (monitoraggio)
    ("corteccia_cingolata", "corteccia_prefrontale", 0.4, "eccitatoria"),
    ("corteccia_cingolata", "amigdala", 0.3, "eccitatoria"),

    # DMN
    ("default_mode_network", "ippocampo", 0.4, "eccitatoria"),
    ("default_mode_network", "corteccia_cingolata", 0.3, "eccitatoria"),
]

# ── Simulazione ─────────────────────────────────────────────────

SIM_TIMESTEP = 1.0        # ms per tick di simulazione
SIM_TICKS_PER_INPUT = 100  # tick per processare un input (100ms di tempo cerebrale)
SPIKE_THRESHOLD = 30.0     # mV — standard Izhikevich

# ── Coscienza (Global Workspace) ────────────────────────────────

CONSCIOUSNESS_CONFIG = {
    "broadcast_threshold": 0.6,   # attività minima per broadcast
    "attention_decay": 0.95,       # decadimento spotlight attenzione
    "working_memory_slots": 5,     # slot di working memory (Miller: 7±2)
    "integration_window": 50,      # ms per integrare info
}

# ── Emozioni ────────────────────────────────────────────────────

EMOTION_VALENCE = {
    "neutrale": 0.0,
    "curiosità": 0.3,
    "gioia": 0.8,
    "eccitazione": 0.7,
    "sorpresa": 0.4,
    "confusione": -0.1,
    "tristezza": -0.6,
    "malinconia": -0.3,
    "paura": -0.5,
    "ansia": -0.4,
    "rabbia": -0.6,
    "frustrazione": -0.4,
    "tenerezza": 0.7,
    "gratitudine": 0.9,
    "meraviglia": 0.8,
    "noia": -0.3,
    "ironia": 0.2,
    "nostalgia": 0.1,
}

# ── ANSI Colors ─────────────────────────────────────────────────

ANSI = {
    "reset": "\033[0m",
    "think_prefix": "\033[2;3;33m",
    "think_text": "\033[2;3;90m",
    "ai_prefix": "\033[1;36m",
    "ai_text": "\033[0m",
    "thought_prefix": "\033[2;35m",
    "thought_text": "\033[2;3m",
    "system": "\033[2;33m",
    "neuro_da": "\033[38;5;214m",      # arancione dopamina
    "neuro_5ht": "\033[38;5;183m",     # lavanda serotonina
    "neuro_ne": "\033[38;5;196m",      # rosso noradrenalina
    "neuro_gaba": "\033[38;5;117m",    # azzurro GABA
    "neuro_ach": "\033[38;5;155m",     # verde acetilcolina
    "neuro_glu": "\033[38;5;220m",     # giallo glutammato
}
