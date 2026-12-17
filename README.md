# LATC Token Communication Simulation

This project simulates a ground vehicle transmitting tokenized image and text data to a control center under co-channel interference. The LATC transmitter uses a DQN to select an image token count, transmit power, and channel. A separate DQN controls the simulated interferer.

## Repository structure

| Path | Purpose |
| --- | --- |
| `latc_main_LATC.py` | Simulation entry point |
| `algorithm/` | DQN implementations for the transmitter and interferer |
| `Env/` | Communication environment and state transitions |
| `Function/` | Action tables, channel calculations, and performance metrics |
| `jammer/` | Interferer state, action selection, and reward |
| `parameter_setting/` | Experiment configuration |
| `latc_inputs/importance_accu.csv` | Ten precomputed cumulative token similarity ratios |
| `saveandplot/` | MATLAB export |
| `results/LATC/` | Experiment results |

## Requirements

Use Python 3.10 or later. Both agents select CUDA when it is available and fall back to the CPU.

```bash
python -m pip install -r requirements.txt
```

For GPU acceleration, use a PyTorch build that matches your CUDA environment.

## Running the experiment

Run from the project root.

```bash
python latc_main_LATC.py
```

## Configuration

Edit `parameter_setting/parameter_setting.py` to set the experiment length, node positions, transmit power and channel choices, channel and packet parameters, reward weights, and DQN hyperparameters.

Each configured input set contains 8,160 image tokens at 10 bits each and 9 text tokens at 32 bits each. Every time step models two input sets, while the token-count parameters continue to describe one set. Each action selects the image token count per set, and all text tokens in both sets are included. The resulting data size is multiplied by two. Packet payload size is 600 bits and channel bandwidth is 20 MHz. The transmitter state uses the ten values in `latc_inputs/importance_accu.csv`, stored as one comma-separated row in ascending order within `[0, 1]`.

## Outputs

Each completed run saves `results/LATC/LATC_YYYYMMDDHHMMSS.mat`. The file contains one matrix per metric, with episodes as rows and time steps as columns.

| MAT variable | Meaning |
| --- | --- |
| `latency` | Transmission latency in seconds |
| `energy_consumption` | Communication energy in millijoules |
| `packet_loss` | Packet loss ratio |
| `sinr` | Linear signal-to-interference-plus-noise ratio |
| `received_packets` | Successfully received packet count |
| `packet_count` | Transmitted packet count |
| `utility` | LATC transmitter reward |

## Reproducibility

Keep a copy of the parameter file and the input CSV with each result. Record the Python and PyTorch versions and whether the run used a CPU or GPU. Each episode starts with freshly initialized agents, and the entry point leaves the random seed unset.

## Citation

Cite the associated paper when using this simulation in research.
