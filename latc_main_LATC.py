import numpy as np
from tqdm import tqdm

from algorithm.DQN_LATC import DQN_LATC
from Env.env import Env_LATC
from Function import function as f
from jammer.jammer import Jammer_LATC
from parameter_setting import parameter_setting as ps
from saveandplot import SaveAndPlot as sp


def main():
    importance_accu = np.loadtxt(ps.IMPORTANCE_CSV_PATH, delimiter=",", dtype=np.float32)
    action_map = f.build_action_map_LATC(
        ps.TOKEN_NUM_SET, ps.POWER_SET, ps.CHANNEL_SET
    )
    jammer_action_map = f.build_jammer_action_map_LATC(
        ps.JAMMER_POWER_SET, ps.JAMMER_CHANNEL_SET
    )
    agent = DQN_LATC(**ps.DQN_PARAMS)
    jammer_agent = Jammer_LATC(jammer_action_map, ps.JAMMER_DQN_PARAMS)
    env = Env_LATC(importance_accu)
    position = np.asarray(ps.INITIAL_POSITION, dtype=np.float32)

    shape = (ps.EPISODE, ps.TIME_STEP)
    save_array = {name: np.zeros(shape) for name in ps.METRIC_NAMES}

    for episode in range(ps.EPISODE):
        agent.reset()
        jammer_agent.reset()
        state = env.initial_state(position)
        jammer_state = jammer_agent.build_state(env.tx_channel_gain(position))

        for time_step in tqdm(
            range(ps.TIME_STEP), desc=f"Episode {episode + 1}/{ps.EPISODE}", unit="step"
        ):
            action_idx = agent.choose_action(state)
            action = action_map[action_idx]
            jammer_action_idx, jammer_action = jammer_agent.choose_action(jammer_state)
            jammer_power, jammer_channel = jammer_action

            next_state, utility, performance = env.start(
                position=position,
                action=action,
                jammer_state=(jammer_power, jammer_channel),
            )

            agent.learn(state, next_state, action_idx, utility)
            _, tx_power, tx_channel = action
            next_jammer_state = jammer_agent.build_state(
                performance["channel_gain"], tx_channel, tx_power
            )
            jammer_agent.learn(
                jammer_state,
                next_jammer_state,
                jammer_action_idx,
                sinr=performance["sinr"],
                jammer_power=jammer_power,
            )

            for name, values in save_array.items():
                values[episode, time_step] = performance[name]

            state = next_state
            jammer_state = next_jammer_state

    sp.save_results(save_array)


if __name__ == "__main__":
    main()
