"""
TCP client for the Nordson Ultimus Plus adhesive dispenser's register gateway
"""
import socket
import time
from typing import List, Optional

TRIGGER_REGISTER = 0


class UltimusPlus:

    def __init__(self, ip: str = '172.16.0.42', port: int = 9000, timeout: float = 2.0):
        self.ip = ip
        self.port = port
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None

    def connect(self) -> None:
        self.close()
        self.sock = socket.create_connection((self.ip, self.port), timeout=self.timeout)

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def command(self, command: str) -> List[int]:
        """Send a command and return the values following the echoed request."""
        try:
            reply = self._exchange(command)
        except OSError:
            # Register writes are idempotent, so one resend after reconnecting is safe.
            self.connect()
            reply = self._exchange(command)

        fields = reply.rstrip(';').split(',')
        sent = command.split(',')
        if fields[:len(sent)] != sent:
            raise RuntimeError(f"Unexpected dispenser reply '{reply}' to '{command}'")
        return [int(value) for value in fields[len(sent):]]

    def _exchange(self, command: str) -> str:
        if self.sock is None:
            self.connect()
        self.sock.sendall(f'{command};'.encode('ascii'))
        reply = b''
        while not reply.endswith(b';'):
            chunk = self.sock.recv(1024)
            if not chunk:
                raise ConnectionError('Dispenser closed the connection')
            reply += chunk
        return reply.decode('ascii')

    def read_registers(self, start: int, count: int) -> List[int]:
        return self.command(f'3,{start},{count}')

    def write_register(self, register: int, value: int) -> None:
        self.command(f'16,{register},1,{value}')

    def trigger(self) -> None:
        """Pulse the trigger LOW -> HIGH -> LOW; in timed mode this dispenses one shot."""
        self.write_register(TRIGGER_REGISTER, 0)
        time.sleep(0.02)
        self.write_register(TRIGGER_REGISTER, 1)
        time.sleep(0.02)
        self.write_register(TRIGGER_REGISTER, 0)


if __name__ == '__main__':
    dispenser = UltimusPlus()
    dispenser.connect()
    print(f"Registers 0-3: {dispenser.read_registers(0, 4)}")
    dispenser.close()
