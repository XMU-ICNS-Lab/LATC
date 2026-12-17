# -*- coding: utf-8 -*-

import math

import numpy as np

from parameter_setting import parameter_setting as ps


def dbm_to_mw_LATC(dbm_value):
    return 10 ** (dbm_value / 10.0)


def get_distance_numpy_LATC(point_a, point_b):
    return np.linalg.norm(np.asarray(point_a) - np.asarray(point_b))


def calculate_path_loss_LATC(distance):
    if distance == 0:
        return ps.PATH_LOSS_REFERENCE_DB
    return ps.PATH_LOSS_REFERENCE_DB + 10 * ps.PATH_LOSS_EXPONENT * math.log10(distance)


def calculate_channel_gain_LATC(distance):
    channel_gain = 10 ** (-calculate_path_loss_LATC(distance) / 10.0)
    return min(channel_gain, ps.MAX_CHANNEL_GAIN)


def interference_jam_LATC(channel, jammer_channel, jammer_gain, jammer_power):
    if int(channel) == int(jammer_channel):
        return jammer_gain * jammer_power
    return 0.0


def sinr_LATC(channel_gain, interference, power):
    noise_power = ps.NOISE_POWER_MULTIPLIER * dbm_to_mw_LATC(ps.AWGN_P_DBM)
    value = power * channel_gain / (interference + noise_power)
    return min(value, ps.SINR_CAP)


def calculate_packet_loss_LATC(sinr, threshold=8):
    if sinr <= 5:
        return 1
    elif sinr <= 10:
        return 0.8
    elif sinr <= 20:
        return 0.4
    elif sinr <= 30:
        return 0.1
    else:
        return 1e-6


def shannon_capacity_LATC(sinr):
    return ps.CHANNEL_BANDWIDTH * math.log2(1.0 + max(sinr, 0.0))


def cal_latency_LATC(data_bits, data_rate, packet_once_number):
    if data_bits <= 0:
        return 0.0
    if data_rate <= 0 or not math.isfinite(data_rate):
        return np.inf

    packet_count = math.ceil(data_bits / packet_once_number)
    if packet_count <= 1:
        return ps.PACKET_OVERHEAD_S + data_bits / data_rate

    full_packet_latency = (
        ps.PACKET_OVERHEAD_S + packet_once_number / data_rate
    ) * (packet_count - 1)
    last_packet_bits = data_bits - packet_once_number * (packet_count - 1)
    return ps.PACKET_OVERHEAD_S + full_packet_latency + last_packet_bits / data_rate


def cal_energy_LATC(power_mw, latency_s):
    if not math.isfinite(latency_s):
        return np.inf
    return power_mw * latency_s


def cal_utility_LATC(
    received_packets,
    sinr,
    latency_s,
    energy_mj,
):
    return (
        ps.RECEIVED_PACKETS_WEIGHT * received_packets
        - ps.LATENCY_WEIGHT * latency_s * 1000
        - ps.ENERGY_WEIGHT * energy_mj
        + ps.SINR_WEIGHT * sinr
    )


def build_action_map_LATC(token_num_set, power_set, channel_set):
    actions = []
    for token_num in token_num_set:
        for power in power_set:
            for channel in channel_set:
                actions.append([int(token_num), float(power), int(channel)])
    return np.asarray(actions, dtype=np.float32)


def build_jammer_action_map_LATC(power_set, channel_set):
    actions = []
    for power in power_set:
        for channel in channel_set:
            actions.append([power, channel])
    return np.asarray(actions, dtype=np.float32)
