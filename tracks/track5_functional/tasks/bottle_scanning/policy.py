from tracks.track5_functional.kitchen_policy import KitchenPolicy


class ScriptPolicy(KitchenPolicy):
    skill = "bottle_scanning"

    def joints(self, handles, close=1):
        return super().joints(handles + [-0.009, 0.008, 0.003], close)

    def handles(self):
        return [[*self.poses[n]["pos"][:2], z] for n, z in [("bottle", 0.166), ("scanner", 0.11)]]

    def perform(self, start):
        lifted = start + [0, 0, 0.05]
        yield from self.follow(start, lifted, 48)
        yield from self.follow(lifted, [[-0.12, 0.093, 0.216], [0.12, 0.07, 0.173]], 75)
