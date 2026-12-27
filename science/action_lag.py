"""Substep delay state shared by training and paired evaluation."""

from collections import deque


class Lag(deque):
    # Keep the complete substep history when lag increases again.
    lag = 6

    def __getitem__(self, i):
        if i != 0:
            raise ValueError("unexpected upstream delay access")
        return super().__getitem__(-1 - int(self.lag))
