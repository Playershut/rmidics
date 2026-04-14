#!/usr/bin/env python3
"""
Сервер для измерения скорости приёма данных.
Слушает TCP-порт, принимает данные и вычисляет пропускную способность.
"""

import socket
import time
import argparse

def run_server(port, report_interval=1):
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind(('0.0.0.0', port))
    server_socket.listen(1)
    print(f"Сервер запущен на порту {port}, ожидание подключения...")

    conn, addr = server_socket.accept()
    print(f"Подключение от {addr}")

    total_bytes = 0
    start_time = time.time()
    last_report = start_time

    try:
        while True:
            data = conn.recv(65536)
            if not data:
                break
            total_bytes += len(data)
            now = time.time()
            if now - last_report >= report_interval:
                elapsed = now - start_time
                rate_mbps = (total_bytes * 8) / (elapsed * 1_000_000)
                print(f"Получено: {total_bytes / (1024*1024):.2f} MB, "
                      f"средняя скорость: {rate_mbps:.2f} Mbps")
                last_report = now
    except KeyboardInterrupt:
        pass
    finally:
        conn.close()
        server_socket.close()

    elapsed = time.time() - start_time
    rate_mbps = (total_bytes * 8) / (elapsed * 1_000_000) if elapsed > 0 else 0
    print(f"\nИтого: {total_bytes / (1024*1024):.2f} MB за {elapsed:.2f} с")
    print(f"Средняя скорость: {rate_mbps:.2f} Mbps")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сервер для теста скорости")
    parser.add_argument("-p", "--port", type=int, default=5001,
                        help="Порт для приёма данных (по умолчанию 5001)")
    parser.add_argument("-r", "--report", type=int, default=1,
                        help="Интервал вывода отчёта в секундах (по умолчанию 1)")
    args = parser.parse_args()
    run_server(args.port, args.report)