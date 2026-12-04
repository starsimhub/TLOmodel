import datetime
import random
import time

import pandas as pd

try:
    import psutil
except ImportError:
    psutil = None

from tlo import Module, Simulation, logging
from tlo.util import hash_dataframe

logger = logging.getLogger("tlo.profiling")
logger.setLevel(logging.INFO)


def memory_statistics() -> dict[str, float]:
    """
    Extract memory usage statistics in current process using `psutil` if available.
    Statistics are returned as a dictionary. If `psutil` not installed an empty dict is returned.
    
    Key / value pairs are:
    memory_rss_MiB: float
        Resident set size in mebibytes. The non-swapped physical memory the process has used.
    memory_vms_MiB: float
        Virtual memory size in mebibytes. The total amount of virtual memory used by the process.
    memory_uss_MiB: float
        Unique set size in mebibytes. The memory which is unique to a process and which would be freed if the process
        was terminated right now
    """
    if psutil is None:
        return {}
    process = psutil.Process()
    memory_info = process.memory_full_info()
    return {
        "memory_rss_MiB": memory_info.rss / 2**20,
        "memory_vms_MiB": memory_info.vms / 2**20,
        "memory_uss_MiB": memory_info.uss / 2**20,
    }


class LogProgress(Module):
    """ Logs the time taken and the memory used, every few months (for profiling) """
    def __init__(self, name='logprogress', frequency_months=3):
        super().__init__(name=name)
        self.frequency_months = frequency_months
        self.time = time.time()

    def init_post(self):
        super().init_post()
        self.regular(self.log, months=self.frequency_months)

    def log(self):
        now = time.time()
        duration = (now - self.time) / 60  # minutes
        self.time = now
        logger.info(
            key="stats",
            data={
                "time": datetime.datetime.now().isoformat(),
                "duration_minutes": duration,
                "number_alive": len(self.sim.people.alive.uids),
                "number_ever": int(self.sim.people.uid.len_used),
                **memory_statistics(),
            },
        )


def schedule_profile_log(sim: Simulation, frequency_months: int = 3) -> None:
    """Registers the module that logs progress, used only for profiling (call before the simulation is initialised)"""
    sim.register(LogProgress(frequency_months=frequency_months), sort_modules=False, check_all_dependencies=False)


def print_checksum(sim: Simulation) -> None:
    """Output checksum of dataframe to screen"""
    logger.info(
        key="msg", data=f"Population checksum: {hash_dataframe(sim.population.props)}"
    )


def save_population(sim: Simulation) -> None:
    df: pd.DataFrame = sim.population.props
    filename = "profiling_population_%010x.pickle" % random.randrange(16**10)
    df.to_pickle(filename)
    logger.info(key="msg", data=f"Pickled population dataframe: {filename}")
