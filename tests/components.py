"""Small components shared by more than one test file."""

from dt_tools import Component


class SampledPower(Component):
    """Publishes the next of a list of power samples each time it runs."""

    name = "rom"
    requires = set()
    provides = {"power"}
    state_attrs = ("runs",)

    def __init__(self, samples):
        self.samples = list(samples)
        self.runs = 0

    def execute(self, ctx):
        """Publish this run's sample."""
        ctx["power"] = self.samples[self.runs]

    def finalize_step(self, ctx):
        """Move on to the next sample."""
        self.runs += 1
