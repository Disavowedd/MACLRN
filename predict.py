
import time
from collections import deque

import numpy as np
import pandas as pd
import joblib
import serial
from serial.tools import list_ports

BAUD_RATE = 115200
MODEL_PATH = "random_forest_model.joblib"

FILTER_SIZE = 5
MOVEMENT_THRESHOLD = 0.5
VELOCITY_SMOOTHING = 0.3

STEP_SIZE = 5


def choose_port():
    ports = list(list_ports.comports())

    if not ports:
        raise RuntimeError("No serial ports found.")

    for i, port in enumerate(ports, start=1):
        print(f"{i}. {port.device} - {port.description}")

    while True:
        choice = input("Select your Arduino port number: ")

        if choice.isdigit() and 1 <= int(choice) <= len(ports):
            return ports[int(choice) - 1].device

        print("Invalid selection.")


def main():
    model = joblib.load(MODEL_PATH)

    feature_columns = list(model.feature_names_in_)

    expected_features = [
        "velocity_cm_s",
        "acceleration_cm_s2"
    ]

    if feature_columns != expected_features:
        raise ValueError(
            f"Model expects {feature_columns}, "
            f"but this script supports {expected_features}."
        )

    port = choose_port()

    connection = serial.Serial(port, BAUD_RATE, timeout=1)
    time.sleep(2)
    connection.reset_input_buffer()

    distance_buffer = deque(maxlen=FILTER_SIZE)

    previous_distance = None
    previous_time = None
    previous_velocity = None
    smoothed_velocity = 0

    reading_count = 0

    print("\nReal-Time Movement Recognition")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            line = connection.readline().decode(
                "utf-8", errors="ignore"
            ).strip()

            try:
                distance = float(line)
            except ValueError:
                continue

            if not 0 < distance <= 400:
                continue

            current_time = time.monotonic()

            distance_buffer.append(distance)

            if len(distance_buffer) < FILTER_SIZE:
                continue

            filtered_distance = float(np.median(distance_buffer))

            if previous_distance is None:
                previous_distance = filtered_distance
                previous_time = current_time
                continue

            elapsed = current_time - previous_time

            if elapsed <= 0:
                continue

            velocity = (
                filtered_distance - previous_distance
            ) / elapsed

            if abs(velocity) < MOVEMENT_THRESHOLD:
                velocity = 0

            smoothed_velocity = (
                VELOCITY_SMOOTHING * velocity
                + (1 - VELOCITY_SMOOTHING) * smoothed_velocity
            )

            acceleration = 0

            if previous_velocity is not None:
                acceleration = (
                    smoothed_velocity - previous_velocity
                ) / elapsed

            previous_distance = filtered_distance
            previous_time = current_time
            previous_velocity = smoothed_velocity

            reading_count += 1

            if reading_count % STEP_SIZE != 0:
                continue

            input_data = pd.DataFrame(
                [[smoothed_velocity, acceleration]],
                columns=feature_columns
            )

            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]

            print(
                f"Velocity: {smoothed_velocity:.2f} cm/s | "
                f"Acceleration: {acceleration:.2f} cm/s² | "
                f"Movement: {prediction}"
            )

            print("Probabilities:")

            for label, probability in zip(
                model.classes_, probabilities
            ):
                print(f"  {label}: {probability:.2%}")

            print()

    except KeyboardInterrupt:
        print("\nStopping real-time recognition.")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
