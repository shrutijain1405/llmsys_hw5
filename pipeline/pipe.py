from typing import Any, Iterable, Iterator, List, Optional, Union, Sequence, Tuple, cast

import torch
from torch import Tensor, nn
import torch.autograd
import torch.cuda
from .worker import Task, create_workers
from .partition import _split_module

def _clock_cycles(num_batches: int, num_partitions: int) -> Iterable[List[Tuple[int, int]]]:
    '''Generate schedules for each clock cycle.

    An example of the generated schedule for m=3 and n=3 is as follows:
    
    k (i,j) (i,j) (i,j)
    - ----- ----- -----
    0 (0,0)
    1 (1,0) (0,1)
    2 (2,0) (1,1) (0,2)
    3       (2,1) (1,2)
    4             (2,2)

    where k is the clock number, i is the index of micro-batch, and j is the index of partition.

    Each schedule is a list of tuples. Each tuple contains the index of micro-batch and the index of partition.
    This function should yield schedules for each clock cycle.
    '''
    # BEGIN_HW5_2_1
    k = num_batches + num_partitions - 1
    done = set()

    for cycle in range(k):
        
        schedule = []
        for i in range(num_batches):
            for j in range(num_partitions):
                if( (i, j) in done ):
                    continue
                if i + j <= cycle:
                    done.add((i, j))
                    schedule.append((i, j))
                    break

        yield schedule
    # END_HW5_2_1

class Pipe(nn.Module):
    def __init__(
        self,
        module: nn.ModuleList,
        split_size: int = 1,
    ) -> None:
        super().__init__()

        self.split_size = int(split_size)
        self.partitions, self.devices = _split_module(module)
        (self.in_queues, self.out_queues) = create_workers(self.devices)

    def forward(self, x):
        ''' Forward the input x through the pipeline. The return value should be put in the last device.

        Hint:
        1. Divide the input mini-batch into micro-batches.
        2. Generate the clock schedule.
        3. Call self.compute to compute the micro-batches in parallel.
        4. Concatenate the micro-batches to form the mini-batch and return it.
        
        Please note that you should put the result on the last device. Putting the result on the same device as input x will lead to pipeline parallel training failing.
        '''
        # BEGIN_HW5_2_2
        device = self.devices[-1]
        microbatches = list(torch.split(x, self.split_size))
        sequences = _clock_cycles(len(microbatches), len(self.partitions))

        for schedule in sequences:
            self.compute(microbatches, schedule)

        return torch.cat(microbatches).to(device)
        # END_HW5_2_2

    def compute(self, batches, schedule: List[Tuple[int, int]]) -> None:
        '''Compute the micro-batches in parallel.

        Hint:
        1. Retrieve the partition and microbatch from the schedule.
        2. Use Task to send the computation to a worker. 
        3. Use the in_queues and out_queues to send and receive tasks.
        4. Store the result back to the batches.
        '''
        partitions = self.partitions
        devices = self.devices

        # BEGIN_HW5_2_2
        for s in schedule:
            mbatch = batches[s[0]]
            part_idx = s[1]

            our_task = Task(lambda p = part_idx, m=mbatch: partitions[p](m.to(devices[p])))
            self.in_queues[part_idx].put(our_task)
        
        for s in schedule:
            part_idx = s[1]
            status, res = self.out_queues[part_idx].get()
            if status:
                batches[s[0]] = res[1]
        # END_HW5_2_2

