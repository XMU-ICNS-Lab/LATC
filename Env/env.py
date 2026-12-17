# -*- coding: utf-8 -*-
from __future__ import annotations

import math

import numpy as np

from Function import function as f
from parameter_setting import parameter_setting as ps


class Env_LATC:

    def __init__(self, importance_accu):
        self.importance_accu = importance_accu
        self.previous_jammer_channel = None

    @staticmethod
    def _clip01(value):
        return np.clip(value, 0.0, 1.0)

    def _build_state(
        self,
        data_bits,
        channel_gain,
        interference,
        packet_loss,
        energy_mj,
        latency_s,
        sinr,
        received_packets,
        jammed_channel,
        interference_type,
    ):
        data_norm = data_bits / max(
            ps.TOTAL_DATA_BITS, 1
        )
        gain_norm = channel_gain / ps.MAX_CHANNEL_GAIN
        interference_norm = interference / ps.MAX_INTERFERENCE
        energy_norm = energy_mj / ps.MAX_ENERGY_MJ
        latency_norm = latency_s / ps.MAX_LATENCY_S
        sinr_norm = sinr / ps.MAX_SINR
        received_norm = received_packets / max(
            ps.MAX_RECEIVED_PACKETS, 1
        )

        return np.asarray(
            [
                self._clip01(data_norm),
                *self.importance_accu,
                self._clip01(gain_norm),
                self._clip01(interference_norm),
                self._clip01(packet_loss),
                self._clip01(energy_norm),
                self._clip01(latency_norm),
                self._clip01(sinr_norm),
                self._clip01(received_norm),
                jammed_channel,
                interference_type,
            ],
            dtype=np.float32,
        )

    def tx_channel_gain(self, position):
        distance = f.get_distance_numpy_LATC(position, ps.CENTER_POSITION)
        return f.calculate_channel_gain_LATC(distance)

    def initial_state(self, position):
        self.previous_jammer_channel = None
        return self._build_state(
            data_bits=ps.TOTAL_DATA_BITS,
            channel_gain=self.tx_channel_gain(position),
            interference=0.0,
            packet_loss=0.0,
            energy_mj=0,
            latency_s=0.0,
            sinr=0.0,
            received_packets=0,
            jammed_channel=0,
            interference_type=0,
        )

    def start(
        self,
        position,
        action,
        jammer_state,
    ):
        token_num, power, channel = action
        token_num = min(int(token_num), ps.IMAGE_TOKEN_NUM)
        token_num = max(token_num, 1)
        channel = int(channel)

        selected_data_bits = (
            token_num * ps.BITS_PER_TOKEN + ps.TEXT_DATA_BITS
        ) * ps.INPUT_SET_COUNT
        channel_gain = self.tx_channel_gain(position)

        jammer_power, jammer_channel = jammer_state
        jammer_channel = int(jammer_channel)
        jammer_distance = f.get_distance_numpy_LATC(ps.JAMMER_POSITION, ps.CENTER_POSITION)
        jammer_gain = f.calculate_channel_gain_LATC(jammer_distance)
        interference = f.interference_jam_LATC(
            channel,
            jammer_channel,
            jammer_gain,
            jammer_power,
        )

        sinr = f.sinr_LATC(channel_gain, interference, power)
        data_rate = f.shannon_capacity_LATC(sinr)
        latency_s = f.cal_latency_LATC(
            selected_data_bits,
            data_rate,
            ps.PACKET_ONCE_NUMBER,
        )

        packet_count = math.ceil(
            selected_data_bits / ps.PACKET_ONCE_NUMBER
        )
        packet_loss = f.calculate_packet_loss_LATC(sinr)
        # print(sinr)
        received_packets = int(round(packet_count * (1.0 - packet_loss)))
        energy_mj = f.cal_energy_LATC(power, latency_s)
        utility = f.cal_utility_LATC(
            received_packets,
            sinr,
            latency_s,
            energy_mj,
        )

        jammed_channel = 0
        interference_type = 0
        if interference > 0:
            jammed_channel = jammer_channel
            interference_type = 1 if jammer_channel == self.previous_jammer_channel else 2

        next_state = self._build_state(
            data_bits=selected_data_bits,
            channel_gain=channel_gain,
            interference=interference,
            packet_loss=packet_loss,
            energy_mj=energy_mj,
            latency_s=latency_s,
            sinr=sinr,
            received_packets=received_packets,
            jammed_channel=jammed_channel,
            interference_type=interference_type,
        )
        self.previous_jammer_channel = jammer_channel

        performance = {
            "token_num": token_num,
            "image_token_num": token_num,
            "text_token_num": ps.TEXT_TOKEN_NUM,
            "selected_data_bits": selected_data_bits,
            "channel_gain": channel_gain,
            "interference": interference,
            "sinr": sinr,
            "data_rate": data_rate,
            "latency": latency_s,
            "packet_count": packet_count,
            "received_packets": received_packets,
            "packet_loss": packet_loss,
            "energy_consumption": energy_mj,
            "utility": utility,
        }
        return next_state, utility, performance
