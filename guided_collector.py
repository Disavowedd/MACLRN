
import csv
import time
import threading
from datetime import datetime
from collections import deque
from statistics import median

import serial
from serial.tools import list_ports

BAUD_RATE = 115200
OUTPUT_FILE = "movement_dataset.csv"
SAMPLE_INTERVAL = 0.1

FILTER_SIZE = 5
MOVEMENT_THRESHOLD = 0.5
VELOCITY_SMOOTHING = 0.3

LABELS = {
    "1": "APPROACHING",
    "2": "MOVING_AWAY",
    "3": "STATIONARY",
    "4": "IRREGULAR"
}


def choose_port():
    ports = list(list_ports.comports())

    if not ports:
        raise RuntimeError("No serial ports found.")

    for i, port in enumerate(ports, start=1):
        print(f"{i}. {port.device} - {port.description}")

    while True:
        choice = input("Select Port: ")

        if choice.isdigit() and 1 <= int(choice) <= len(ports):
            return ports[int(choice) - 1].device

        print("Invalid selection.")


def main():
    port = choose_port()

    connection = serial.Serial(port, BAUD_RATE, timeout=1)
    time.sleep(2)
    connection.reset_input_buffer()

    file = open(OUTPUT_FILE, "a", newline="")
    writer = csv.writer(file)

    if file.tell() == 0:
        writer.writerow([
            "timestamp",
            "session_id",
            "label",
            "distance_cm",
            "velocity_cm_s",
            "acceleration_cm_s2"
        ])
        file.flush()

    state = {
        "label": None,
        "session_id": None,
        "count": 0
    }

    stop_event = threading.Event()

    def read_sensor():
        distance_buffer = deque(maxlen=FILTER_SIZE)

        previous_distance = None
        previous_velocity = None
        previous_time = None
        smoothed_velocity = None
        current_session = None

        while not stop_event.is_set():
            line = connection.readline().decode(
                "utf-8", errors="ignore"
            ).strip()

            try:
                raw_distance = float(line)

                if raw_distance <= 0 or raw_distance > 400:
                    continue

                current_label = state["label"]
                session_id = state["session_id"]

                if current_label is None:
                    continue

                # Reset calculations for a new session
                if session_id != current_session:
                    distance_buffer.clear()

                    previous_distance = None
                    previous_velocity = None
                    previous_time = None
                    smoothed_velocity = None

                    current_session = session_id

                distance_buffer.append(raw_distance)

                if len(distance_buffer) < FILTER_SIZE:
                    continue

                # Median filter
                distance = median(distance_buffer)

                current_time = time.monotonic()

                acceleration = 0.0

                if previous_distance is not None:
                    elapsed = current_time - previous_time

                    if elapsed > 0:
                        # Calculate velocity
                        velocity = (
                            distance - previous_distance
                        ) / elapsed

                        # Ignore insignificant movement
                        if abs(velocity) < MOVEMENT_THRESHOLD:
                            velocity = 0.0

                        # Smooth velocity
                        if smoothed_velocity is None:
                            smoothed_velocity = velocity
                        else:
                            smoothed_velocity = (
                                VELOCITY_SMOOTHING * velocity
                                + (1 - VELOCITY_SMOOTHING)
                                * smoothed_velocity
                            )

                        # Calculate acceleration
                        if previous_velocity is not None:
                            acceleration = (
                                smoothed_velocity - previous_velocity
                            ) / elapsed

                        previous_velocity = smoothed_velocity

                previous_distance = distance
                previous_time = current_time

                # Save dataset
                writer.writerow([
                    datetime.now().isoformat(
                        timespec="milliseconds"
                    ),
                    session_id,
                    current_label,
                    round(distance, 2),
                    round(smoothed_velocity if smoothed_velocity is not None else 0.0, 2),
                    round(acceleration, 2)
                ])

                file.flush()
                state["count"] += 1

                if state["count"] % 10 == 0:
                    print(
                        f"\r{current_label}: "
                        f"{state['count']} readings, "
                        f"distance = {distance:.2f} cm, "
                        f"velocity = {smoothed_velocity:.2f} cm/s, "
                        f"acceleration = {acceleration:.2f} cm/s²",
                        end="",
                        flush=True
                    )

            except ValueError:
                continue

    reader = threading.Thread(target=read_sensor, daemon=True)
    reader.start()

    print("1 = Approaching")
    print("2 = Moving away")
    print("3 = Stationary")
    print("4 = Irregular movement")
    print("s = Stop recording")
    print("q = Quit")

    try:
        while True:
            command = input(
                "\n\nChoose a label or stop/quit: "
            ).strip().lower()

            if command in LABELS:
                if state["label"] is not None:
                    print("Stop the current recording first.")
                    continue

                state["count"] = 0

                state["session_id"] = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                state["label"] = LABELS[command]

                print(
                    f"Recording {state['label']}. "
                    "Move the object now."
                )

            elif command == "s":
                if state["label"] is not None:
                    print(
                        f"\nRecorded {state['count']} readings."
                    )

                    state["label"] = None
                    state["session_id"] = None
                    state["count"] = 0

                else:
                    print("No recording is active.")

            elif command == "q":
                break

            else:
                print("Enter 1, 2, 3, 4, s, or q.")

    except KeyboardInterrupt:
        print("\nStopping collector.")

    finally:
        stop_event.set()
        reader.join(timeout=2)
        connection.close()
        file.close()

        print(f"\nSaved data to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
