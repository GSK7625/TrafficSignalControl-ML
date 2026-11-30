"""Max-Pressure theo lane voi xap xi chia deu ro rang tren cac lane dung chung."""

from fractions import Fraction


def movement_weights(env):
    """Chia dong gop cua mot lane dau vao cho cac lane dich duy nhat cua no."""
    movements = sorted({(incoming, outgoing) for _, incoming, outgoing, _ in env.links})
    counts = {lane: 0 for lane in env.incoming_lanes}
    for incoming, _ in movements:
        counts[incoming] += 1
    # shortcut: chia deu theo cau truc, thay bang ty le do thuc te neu co.
    return {(incoming, outgoing): Fraction(1, counts[incoming])
            for incoming, outgoing in movements}


def calculate_pressures(env, state):
    """P(a) = sum w_ij * (q_i - q_j), chi tinh cho cac cap duy nhat co G khi chay.

    q_i/q_j la so xe dung tren toan lane, KHONG phai hang doi do rieng theo tung huong re.
    w_ij=1/d_i la phan bo xap xi, KHONG phai dong bao hoa do duoc.
    d_i gom tat ca movement xuat phat tu i, ke ca movement dang do trong pha dang xet.
    """
    if (len(state["incoming"]) != len(env.incoming_lanes)
            or len(state["outgoing"]) != len(env.outgoing_lanes)):
        raise ValueError("State must match the environment's lane order and lengths")
    incoming_queue = dict(zip(env.incoming_lanes, state["incoming"]))
    outgoing_queue = dict(zip(env.outgoing_lanes, state["outgoing"]))
    weights = movement_weights(env)
    pressures = {}
    for action in env.actions:
        served = {(incoming, outgoing) for index, incoming, outgoing, _ in env.links
                  if env.green_states[action][index] == "G"}
        # Dung phan so chinh xac de giu nguyen truong hop hoa nhau, khong bi sai so dau phay dong.
        pressure = 0
        for incoming, outgoing in sorted(served):
            pressure += weights[incoming, outgoing] * (
                incoming_queue[incoming] - outgoing_queue[outgoing])
        pressures[action] = float(pressure)
    return pressures


def choose_action(env, state):
    """Giu nguyen pressure am; neu hoa nhau thi chon action dau tien trong env.actions."""
    pressures = calculate_pressures(env, state)
    action = max(env.actions, key=pressures.__getitem__)
    return action, pressures


def max_pressure(env):
    """Dung moi truong da reset san; chi SumoEnv thuc thi tin hieu den."""
    state = env.get_state()
    done = False
    while not done:
        action, pressures = choose_action(env, state)
        next_state, reward, done, info = env.step(action)
        yield {**info, "state": state, "pressures": pressures,
               "reward": reward, "done": done}
        state = next_state
