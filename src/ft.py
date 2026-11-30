"""Fixed-Time: xoay vong qua cac pha xanh hop le, moi luot 30 giay xanh."""


def fixed_time(env):
    """Dung moi truong da reset san; hang doi va reward khong bao gio chon action."""
    action_index = 0
    done = False
    while not done:
        action = env.actions[action_index]
        _, _, done, info = env.step(action)
        yield info
        action_index = (action_index + 1) % len(env.actions)
