#!/usr/bin/env python3
"""
Клиент для измерения скорости передачи данных.
Отправляет данные на сервер в течение заданного времени.
"""

import socket
import time
import argparse
import sys

def run_client(server_ip, port, duration=10, buffer_size=65536):
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_socket.connect((server_ip, port))
    print(f"Подключено к {server_ip}:{port}")

    data = b'X' * buffer_size
    start_time = time.time()
    total_bytes = 0
    last_report = start_time

    try:
        while time.time() - start_time < duration:
            client_socket.sendall(data)
            total_bytes += len(data)
            now = time.time()
            if now - last_report >= 1:
                elapsed = now - start_time
                rate_mbps = (total_bytes * 8) / (elapsed * 1_000_000)
                print(f"Отправлено: {total_bytes / (1024*1024):.2f} MB, "
                      f"текущая скорость: {rate_mbps:.2f} Mbps")
                last_report = now
    except KeyboardInterrupt:
        pass
    finally:
        client_socket.close()

    elapsed = time.time() - start_time
    rate_mbps = (total_bytes * 8) / (elapsed * 1_000_000) if elapsed > 0 else 0
    print(f"\nИтого: {total_bytes / (1024*1024):.2f} MB за {elapsed:.2f} с")
    print(f"Средняя скорость: {rate_mbps:.2f} Mbps")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Клиент для теста скорости")
    parser.add_argument("server_ip", help="IP-адрес сервера (например, 10.42.0.1)")
    parser.add_argument("-p", "--port", type=int, default=5001,
                        help="Порт сервера (по умолчанию 5001)")
    parser.add_argument("-d", "--duration", type=int, default=10,
                        help="Длительность теста в секундах (по умолчанию 10)")
    args = parser.parse_args()
    run_client(args.server_ip, args.port, args.duration)