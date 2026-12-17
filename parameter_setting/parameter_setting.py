from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EPISODE = 12
TIME_STEP = 2000
RESULT_DIR = PROJECT_ROOT / "results" / "LATC"
METRIC_NAMES = (
    "latency", "energy_consumption", "packet_loss", "sinr",
    "received_packets", "packet_count", "utility",
)

INITIAL_POSITION = [-720.0, -500.0, 0.0]
CENTER_POSITION = [200.0, 200.0, 0.0]
JAMMER_POSITION = [200.0, 846.42, 0.0]

IMAGE_TOKEN_NUM = 8160
BITS_PER_TOKEN = 10
TEXT_TOKEN_NUM = 9
TEXT_TOKEN_BITS = 32
TEXT_DATA_BITS = TEXT_TOKEN_NUM * TEXT_TOKEN_BITS
INPUT_SET_COUNT = 2
DATA_BITS_PER_INPUT = IMAGE_TOKEN_NUM * BITS_PER_TOKEN + TEXT_DATA_BITS
TOTAL_DATA_BITS = DATA_BITS_PER_INPUT * INPUT_SET_COUNT
IMPORTANCE_CSV_PATH = PROJECT_ROOT / "latc_inputs" / "importance_accu.csv"
IMPORTANCE_DIM = 10

TOKEN_NUM_SET = np.arange(3, 9, dtype=np.int64) * (IMAGE_TOKEN_NUM // 8)
POWER_SET = np.array([20, 40, 60, 80, 100], dtype=np.float32)
CHANNEL_SET = np.arange(1, 12, dtype=np.int64)
ACTION_NUM = len(TOKEN_NUM_SET) * len(POWER_SET) * len(CHANNEL_SET)
JAMMER_POWER_SET = POWER_SET.copy()
JAMMER_CHANNEL_SET = np.arange(1, 12, dtype=np.int64)
JAMMER_ACTION_NUM = len(JAMMER_POWER_SET) * len(JAMMER_CHANNEL_SET)

PACKET_ONCE_NUMBER = 600  # bit
PACKET_OVERHEAD_S = 0.000036
CHANNEL_BANDWIDTH = 2e7  # Hz
PATH_LOSS_REFERENCE_DB = 46.8
PATH_LOSS_EXPONENT = 2.0
AWGN_P_DBM = -114.0
NOISE_POWER_MULTIPLIER = 8
SINR_CAP = 40.0

STATE_DIM = 10 + IMPORTANCE_DIM
JAMMER_STATE_DIM = 1 + len(CHANNEL_SET)
MAX_CHANNEL_GAIN = 5e-11
MAX_INTERFERENCE = 1.0
MAX_ENERGY_MJ = 1000.0
MAX_LATENCY_S = 1.0
MAX_SINR = 40.0
MAX_RECEIVED_PACKETS = int(np.ceil(TOTAL_DATA_BITS / PACKET_ONCE_NUMBER))

RECEIVED_PACKETS_WEIGHT = 0.08
LATENCY_WEIGHT = 2.3
ENERGY_WEIGHT = 37.0
SINR_WEIGHT = 1.15
JAMMER_POWER_WEIGHT = 0.05

DQN_PARAMS = {
    "n_states": STATE_DIM,
    "n_actions": ACTION_NUM,
    "Q_gamma": 0.15,
    "epsilon": 0.99,
    "epsi_low": 0.005,
    "alpha": 0.00085,
    "learning_begin": 0,
    "decay": 580,
    "capacity": 60_000,
    "batch_size": 32,
}

JAMMER_DQN_PARAMS = {
    "n_states": JAMMER_STATE_DIM,
    "n_actions": JAMMER_ACTION_NUM,
    "Q_gamma": 0.15,
    "epsilon": 0.90,
    "epsi_low": 0.03,
    "alpha": 0.00005,
    "learning_begin": 0,
    "decay": 420,
    "capacity": 60_000,
    "batch_size": 48,
}
