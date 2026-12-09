# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates the use of the a user-provided logger with redistribute.

$ mpiexec -n 4 python example04_logging_user.py
"""

import logging

import cupy as cp
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import Slab

# Initialize nvmath.distributed.
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nranks = comm.Get_size()
device_id = rank % cp.cuda.runtime.getDeviceCount()
nvmath.distributed.initialize(device_id, comm, backends=["nccl"])

# The global 3-D problem size is (512, 512, 256), initially partitioned on the X axis
# across processes.
X, Y, Z = (512, 512, 256)
shape = Slab.X.shape(rank, (X, Y, Z))

# Create and configure a user logger.
# Any of the features provided by the logging module can be used.
logger = logging.getLogger("userlogger")
logging.getLogger().setLevel(logging.NOTSET)

# Create a file handler for the logger (one file per process) and set level.
handler = logging.FileHandler(f"example04_{rank}.log")
handler.setLevel(logging.DEBUG)

# Create a formatter and associate with handler.
formatter = logging.Formatter("%(asctime)s %(name)-12s %(levelname)-8s %(message)s", datefmt="%m-%d %H:%M:%S")
handler.setFormatter(formatter)

# Associate handler with logger, resulting in a logger with the desired level, format, and
# console output.
logger.addHandler(handler)

with cp.cuda.Device(device_id):
    a = cp.random.rand(*shape, dtype=cp.float64) + 1j * cp.random.rand(*shape, dtype=cp.float64)

# Redistribute the operand so that it is partitioned on the Y axis.
b = nvmath.distributed.distribution.redistribute(a, Slab.X, Slab.Y)

# Synchronize the default stream
with cp.cuda.Device(device_id):
    cp.cuda.get_current_stream().synchronize()
if rank == 0:
    print(f"Input type = {type(a)}, device = {a.device}")
    print(f"Redistribute output type = {type(b)}, device = {b.device}")
