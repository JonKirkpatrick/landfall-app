"""How far a long step is, and how long each kind of work took.

`progress` is called with what is being done, how much of it is done, and how much there is, or 0 if nobody knows.
Downloads count bytes. Everything else also says what it counts, such as "buildings".
"""

import time

OFTEN = 0.25  # Seconds from one report to the next, at least


def nothing(*_):
    pass


def words(done, total, unit=""):
    if unit:
        return f"{done:,} of {total:,} {unit}"
    return f"{done / 1e6:.0f} MB" + (f" of {total / 1e6:.0f}" if total else "")


def counted(things, progress, unit):
    """Hands on one thing after another, and reports how many are done."""
    things = things if hasattr(things, "__len__") else list(things)
    last = None
    for done, thing in enumerate(things):
        now = time.monotonic()
        if last is None or now - last >= OFTEN:
            last = now
            progress(unit, done, len(things), unit)
        yield thing
    if last is not None:
        progress(unit, len(things), len(things), unit)


class Steps:
    """Says what begins, and remembers how long each kind of work took altogether."""

    def __init__(self, say):
        self.say, self.took, self.kind = say, {}, None
        self.since = self.start = time.monotonic()

    def __call__(self, line):
        self.say(line)

    def begin(self, kind, line=None):
        self.end()
        self.kind = kind
        if line:
            self.say(line)

    def end(self):
        now = time.monotonic()
        if self.kind:
            self.took[self.kind] = self.took.get(self.kind, 0.0) + now - self.since
        self.since, self.kind = now, None

    def summary(self):
        """What took longest first, without what hardly took any time."""
        self.end()
        longest = sorted(self.took.items(), key=lambda item: -item[1])
        return ", ".join(f"{kind} {clock(seconds)}" for kind, seconds in longest if seconds >= 1)


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
