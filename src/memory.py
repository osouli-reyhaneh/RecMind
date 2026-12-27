class RecMindMemory:
    def __init__(self):
        self.user_trajectories = {}

    def log_state(self, user_id, action, state_info):
        if user_id not in self.user_trajectories:
            self.user_trajectories[user_id] = []
        self.user_trajectories[user_id].append({'action': action, 'state': state_info})

    def get_trajectory(self, user_id):
        return self.user_trajectories.get(user_id, [])
