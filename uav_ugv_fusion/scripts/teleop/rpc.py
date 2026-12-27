"""Small synchronous MessagePack-RPC client; one connection per worker thread."""
import socket
import time
import msgpack


class RPC:
    lidar_directory = None  # opt-in, unique to the active navigation run
    def __init__(self, host, port, timeout=3):
        self.socket = socket.create_connection((host, port), timeout=timeout)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.timeout = timeout
        self.unpacker = msgpack.Unpacker(raw=False, max_buffer_size=256 * 1024 * 1024)
        self.seq = 0
        self.timing_ms = {}

    def call(self, method, *args):
        started = time.perf_counter()
        try:
            if method == "getLidarData" and RPC.lidar_directory is not None and args[0] == "LidarSensor1":
                from .sensor_buffer import read_lidar
                return read_lidar(RPC.lidar_directory, args[1])
            return self._call(method, *args)
        finally:
            self.timing_ms[method] = self.timing_ms.get(method, 0.)+(time.perf_counter()-started)*1000

    def _call(self, method, *args):
        self.seq += 1
        deadline = time.monotonic() + self.timeout
        self.socket.settimeout(self.timeout)
        self.socket.sendall(msgpack.packb([0, self.seq, method, list(args)], use_bin_type=True))
        while True:
            for message in self.unpacker:
                if message[0] == 1 and message[1] == self.seq:
                    if message[2] is not None:
                        raise RuntimeError(f'{method}: {message[2]}')
                    return message[3]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(method)
            self.socket.settimeout(remaining)
            data = self.socket.recv(1024 * 1024)
            if not data:
                raise ConnectionError('Simulator closed RPC connection')
            self.unpacker.feed(data)

    def close(self):
        self.socket.close()
