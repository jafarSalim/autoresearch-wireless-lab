"""The research tasks. Each trains one configuration on one seed and returns one number."""
from .amc import ModulationClassification
from .ofdm import OFDMChannelEstimation
from .pam4 import PAM4Equalisation

TASKS = {"ofdm": OFDMChannelEstimation, "amc": ModulationClassification, "pam4": PAM4Equalisation}


def get(name: str):
    return TASKS[name]()
