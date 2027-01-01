from tracks.track5_functional.kitchen_policy import KitchenPolicy, move


class ScriptPolicy(KitchenPolicy):
    skill = "pot_transport"

    def handles(self):
        x, y, _ = self.poses["pot"]["pos"]
        return [[x + s * 0.17, y, 0.098] for s in (-1, 1)]

    def perform(self, start):
        lifted = start + [0, 0, 0.065]
        end = lifted.copy()
        end[:, 1] = 0.158
        yield from self.follow(start, lifted, 50)
        yield from self.follow(lifted, end, 92)
        yield from self.follow(end, end - [0, 0, 0.066], 55)
        down = end - [0, 0, 0.066]
        yield from move(self.joints(down), self.joints(down, 0), 26)
        yield from move(self.joints(down, 0), self.joints(down + [0, 0, 0.085], 0), 40)
