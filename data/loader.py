import torch
import numpy as np


class DataPrefetcher:
    def __init__(self, bin_path, batch_size, seq_len, device):
        # Load the memory-mapped file
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device

        # Create a separate CUDA stream for background data transfers
        if torch.cuda.is_available():
            self.stream = torch.cuda.Stream()
        else:
            self.stream = None

        self.next_x = None
        self.next_y = None
        self.preload()

    def preload(self):
        # 1. Random offsets
        ix = torch.randint(len(self.data) - self.seq_len, (self.batch_size,))

        # 2. Extract arrays on CPU
        x_cpu = torch.stack(
            [
                torch.from_numpy((self.data[i : i + self.seq_len]).astype(np.int64))
                for i in ix
            ]
        )
        y_cpu = torch.stack(
            [
                torch.from_numpy(
                    (self.data[i + 1 : i + self.seq_len + 1]).astype(np.int64)
                )
                for i in ix
            ]
        )

        # 3. Ship to GPU asynchronously
        if self.stream:
            with torch.cuda.stream(self.stream):
                # non_blocking=True allows the CPU to move on immediately
                self.next_x = x_cpu.to(self.device, non_blocking=True)
                self.next_y = y_cpu.to(self.device, non_blocking=True)
        else:
            self.next_x = x_cpu.to(self.device)
            self.next_y = y_cpu.to(self.device)

    def next(self):
        if self.stream:
            # Tell the main GPU stream to wait for the transfer stream to finish
            torch.cuda.current_stream().wait_stream(self.stream)

        batch_x, batch_y = self.next_x, self.next_y

        # Immediately start loading the *next* batch in the background
        self.preload()
        return batch_x, batch_y
